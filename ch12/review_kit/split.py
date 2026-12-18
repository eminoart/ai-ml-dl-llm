"""학습·검증·테스트 나누기와 저장"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED
from .data import add_checkout_duration, load_shoppers

NAMES = ("train", "valid", "test")
LABELS = {"train": "학습", "valid": "검증", "test": "테스트"}


def split_three(df, target, seed, stratify):
    """60/20/20으로 나눈다. stratify면 정답 비율을 세 세트에 맞춘다"""
    by = df[target] if stratify else None
    rest, test = train_test_split(df, test_size=0.2, random_state=seed,
                                  stratify=by)
    by = rest[target] if stratify else None
    # 남은 80% 중 25%가 전체의 20%
    train, valid = train_test_split(rest, test_size=0.25,
                                    random_state=seed, stratify=by)
    return train, valid, test


def split_save(df, target, seed=SEED, folder=None, stratify=True,
               show=True):
    """세 세트로 나누고, folder를 주면 CSV로도 저장한다

    같은 df·seed면 언제 다시 불러도 똑같이 나뉜다(2장이 쓴다)
    """
    parts = split_three(df, target, seed, stratify)
    for name, part in zip(NAMES, parts):
        if show:
            rate = part[target].mean()
            print(f"{LABELS[name]} {len(part):,}행, "
                  f"{target} 비율 {rate:.1%}")
        if folder is not None:
            path = folder / f"{name}.csv"
            part.to_csv(path, index=False)
            print("저장:", path)
    return parts


def rate_spread(df, target, seeds=range(20)):
    """seed마다 세 세트의 정답 비율이 얼마나 흔들리나(층화 있음/없음)"""
    rows = []
    for stratify in (True, False):
        for seed in seeds:
            parts = split_three(df, target, seed, stratify)
            for name, part in zip(NAMES, parts):
                rows.append({"층화": "있음" if stratify else "없음",
                             "세트": LABELS[name],
                             "비율": part[target].mean()})
    rates = pd.DataFrame(rows)
    table = rates.groupby(["층화", "세트"], sort=False)["비율"]
    table = table.agg(["min", "max"]).mul(100).round(2)
    table.columns = ["최소(%)", "최대(%)"]
    with pd.option_context("display.unicode.east_asian_width", True):
        print(table.to_string())
    return table


def load_split(drop=("CheckoutDuration",), keep_page_values=True,
               show=True):
    """1장과 같은 순서로 다시 나눈 뒤 뺄 열을 세 세트에서 뺀다

    받기 → 책이 만든 열 덧붙이기 → 중복 정리 → 층화 나누기 → 열 빼기.
    같은 표·같은 행 순서·같은 seed라 1장과 같은 행으로 나뉜다
    """
    df = add_checkout_duration(load_shoppers(), seed=SEED)
    clean = df.drop_duplicates()
    parts = split_save(clean, "Revenue", seed=SEED, show=show)
    drop = list(drop)
    if not keep_page_values:
        drop.append("PageValues")
    if show:
        print("뺀 열:", ", ".join(drop) if drop else "없음")
    return tuple(part.drop(columns=drop) for part in parts)
