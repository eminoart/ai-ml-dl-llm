"""3장 1부 비교표·판정 기록

판정 규칙: 무거운 방법(딥러닝·LLM)의 1,000건당 가정 비용이
전통 ML 대표와 흔들림 안에서 다르면 '흔들림 안'(필요 없음), 범위를
넘어 낮으면 '범위를 넘어 낮음'(필요), 넘어 높으면 '범위를 넘어 높음'.
- 전체 테스트로 잰 방법: 두 반복 범위가 겹치는가(against)
- 표본으로만 잰 방법(LLM 등): 같은 표본으로 다시 채점한 전통 ML 값이
  그 방법의 반복 범위 안인가(within)가 주 규칙, 전체 범위 겹침은
  보조로 함께 적는다(day5 판정 규칙 구현, 4~10장도 같음)
"""
import datetime
import json
from importlib import metadata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .report import show

COST_1000 = "1,000건당 가정 비용(원)"
RANGE = "흔들림 범위(원)"
COLUMNS = ["방법", COST_1000, RANGE, "PR-AUC", "재현율",
           "학습·예측 시간", "비용", "설명 가능성", "전통 ML과 비교"]
VERDICT_FILE = "verdicts.jsonl"
HEAVY = ("딥러닝", "LLM")


def seconds_text(seconds):
    """초를 표 칸 글자로: 0.4초, 12초, 9분 50초"""
    if seconds < 10:
        return f"{seconds:.1f}초"
    if seconds < 60:
        return f"{seconds:.0f}초"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}분 {rest}초"


def against(row, base):
    """한 행의 범위를 전통 ML 범위와 견준다"""
    if row["low"] > base["high"]:
        return "범위를 넘어 높음"
    if row["high"] < base["low"]:
        return "범위를 넘어 낮음"
    return "흔들림 안"


def within(value, row):
    """비교 방법 값 하나가 이 방법의 반복 범위 안인가"""
    if value > row["high"]:
        return "범위를 넘어 낮음"  # 이 방법 범위 전체가 비교 값보다 낮다
    if value < row["low"]:
        return "범위를 넘어 높음"
    return "흔들림 안"


def overlap(row, base):
    """두 범위가 겹친 폭(원). 음수면 그만큼 떨어져 있다"""
    return (min(row["high"], base["high"])
            - max(row["low"], base["low"]))


def judge(row, base):
    """무거운 방법 한 행의 판정과 근거

    row에 base_same(같은 표본으로 다시 채점한 전통 ML 1,000건당 값)이
    있으면 표본 규칙(within)이 판정, 없으면 범위 겹침(against)이 판정
    """
    check = {
        "method": row["name"], "kind": row["kind"],
        "short": row.get("short", row["name"]),
        "low": int(row["low"]), "high": int(row["high"]),
        "overlap": int(overlap(row, base)),
        "overlap_result": against(row, base),
    }
    same = row.get("base_same")
    if same is None:
        check.update(rule="전체 범위 겹침",
                     result=check["overlap_result"])
    else:
        check.update(rule="같은 표본 비교", same_n=row["same_n"],
                     runs=row.get("runs"), base_same=int(same),
                     result=within(same, row))
    return check


def bootstrap_diff(cost_a, cost_b, n=5000, seed=42):
    """같은 표본의 방문별 가정 비용 두 벌로 잰 1,000건당 차이(a-b)

    방문(행)을 n번 다시 뽑아(짝지은 부트스트랩) 차이의 95% 구간과
    a가 더 싼 비율을 돌려준다. 판정(judge)에는 쓰지 않는 보조 근거
    """
    a = np.asarray(cost_a, dtype=float)
    b = np.asarray(cost_b, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (a - b)[picks].mean(axis=1) * 1000
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": int(round(low)), "high": int(round(high)),
            "a_cheaper": round(float(np.mean(diffs < 0)), 3),
            "n": n, "seed": seed}


def verdict_checks(rows):
    """무거운 방법마다 judge 결과(비교표와 판정 기록이 같이 쓴다)"""
    base = next(r for r in rows if r["kind"] == "전통 ML")
    return [judge(row, base) for row in rows if row["kind"] in HEAVY]


def overlap_text(check):
    gap = check["overlap"]
    if gap < 0:
        return f"전체 범위 사이 간격 {-gap:,}원"
    return f"전체 범위 겹침 {gap:,}원"


def reason_text(check, base_name="전통 ML"):
    """판정 근거 한 구절. 끝이 늘 '원'·'안'·'밖'이라 '이라'를 붙인다"""
    if check["rule"] == "전체 범위 겹침":
        return overlap_text(check)
    runs = f"{check['runs']}회" if check.get("runs") else "반복"
    where = "안" if check["result"] == "흔들림 안" else "밖"
    return (f"같은 {check['same_n']}건 {base_name} "
            f"{check['base_same']:,}원이 {runs} 범위"
            f"({check['low']:,}~{check['high']:,}원) {where}")


def show_checks(checks, base_name="전통 ML"):
    """비교표 아래: 방법마다 판정 근거(주 규칙 → 판정, 보조)"""
    print("판정 근거:")
    for check in checks:
        print(f"- {check['method']}: {reason_text(check, base_name)}"
              f" → {check['result']}")
        if check["rule"] != "전체 범위 겹침":
            print(f"  보조: {overlap_text(check)}"
                  f"({check['overlap_result']})")


def range_text(row):
    """흔들림 범위 칸. 범위를 재지 않은 방법(기준선)은 '-'"""
    if row.get("low") is None:
        return "-"
    return f"{row['low']:,}~{row['high']:,}"


def compare_table(rows, show_table=True):
    """1부 비교표. rows는 방법마다 dict 하나

    칸: name·kind(기준선/전통 ML/딥러닝/LLM)·cost_1000·low·high·
    pr_auc·recall·time·cost·explain. 범위를 재지 않았으면 low=None.
    표본으로만 잰 방법은 base_same·same_n·runs도 준다(judge)
    """
    results = {c["method"]: c["result"] for c in verdict_checks(rows)}
    table = pd.DataFrame([{
        "방법": row["name"],
        COST_1000: row["cost_1000"],
        RANGE: range_text(row),
        "PR-AUC": round(row["pr_auc"], 3),
        "재현율": round(row["recall"], 3),
        "학습·예측 시간": row["time"],
        "비용": row["cost"],
        "설명 가능성": row["explain"],
        "전통 ML과 비교": results.get(row["name"], "-"),
    } for row in rows], columns=COLUMNS)
    if show_table:
        show_compare(table)
    return table


def show_compare(table):
    show(table, formatters={COST_1000: "{:,}".format})


def range_numbers(text, cost):
    """'5,100~5,600' → (5100, 5600). '-'면 (cost, cost)"""
    if text == "-":
        return cost, cost
    low, high = text.split("~")
    return int(low.replace(",", "")), int(high.replace(",", ""))


def range_bars(ax, rows):
    """범위를 잰 행에만 흔들림 범위(검은 선)를 그린다(기준선은 없음)"""
    ranged = rows[rows[RANGE] != "-"]
    won = ranged[COST_1000]
    spans = [range_numbers(text, cost)
             for text, cost in zip(ranged[RANGE], won)]
    left = [(cost - low) / 10_000 for cost, (low, _) in zip(won, spans)]
    right = [(high - cost) / 10_000 for cost, (_, high) in zip(won, spans)]
    ax.errorbar(won / 10_000, ranged["방법"], xerr=[left, right],
                fmt="none", ecolor="black", capsize=4)


def compare_plot(table):
    """1,000건당 가정 비용 막대 + 흔들림 범위(검은 선)"""
    rows = table[::-1]
    won = rows[COST_1000]
    costs = won / 10_000
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(rows["방법"], costs, color="#b9a8f7")
    range_bars(ax, rows)
    for y, (cost, label) in enumerate(zip(won, rows["학습·예측 시간"])):
        text = f"{cost:,}원" + ("" if label == "-" else f" · {label}")
        ax.text(costs.max() * 1.02, y, text, va="center", fontsize=9)
    ax.set_xlabel("방문 1,000건당 가정 비용(만 원, 낮을수록 좋음)")
    ax.set_xlim(0, costs.max() * 1.9)
    ax.set_title("1부 비교: 구매 예측(테스트 세트, 검은 선은 흔들림 범위)",
                 fontsize=11)
    fig.tight_layout()
    plt.show()


def compare_path(name):
    return config.SAVED_DIR / f"{name}.csv"


def save_compare(table, name="ch03-compare"):
    """1부 비교표를 CSV로 저장한다(짧은 길이 읽는다)"""
    path = compare_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print("저장:", path)
    return path


def load_compare(name="ch03-compare"):
    """저장한 1부 비교표를 읽어 출력한다"""
    table = pd.read_csv(compare_path(name))
    show_compare(table)
    return table


def package_versions(names=("scikit-learn", "torch", "google-genai",
                            "shap")):
    """판정 기록에 남길 패키지 버전"""
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


VERDICT_HEADS = ("본 차이", "고른 방법", "다시 볼 조건")


def verdict_lines(seen, pick, revisit):
    """장 끝 판정 세 마디를 한 줄씩: 본 차이 / 고른 방법 / 다시 볼 조건

    결과 말(규칙 표기)은 근거로 괄호에만 두고, 사람이 읽을 문장은
    무엇을 보고 무엇을 골랐는지, 언제 다시 볼지로 쓴다
    """
    return "\n".join(f"{head}: {text}" for head, text
                     in zip(VERDICT_HEADS, (seen, pick, revisit)))


def record_verdict(part, chapter, table, verdict, interview, models,
                   task="", data="", checks=None, path=None,
                   revisit=None, caveat=None):
    """판정 기록(saved/verdicts.jsonl)에 이 장의 줄을 쓴다

    같은 부·장의 줄이 이미 있으면 바꿔 쓴다(다시 실행해도 한 줄).
    checks는 verdict_checks 결과(방법마다 규칙·판정·보조 근거).
    revisit(다시 볼 조건 한 줄)·caveat(규칙 표기를 그대로 읽으면
    안 되는 이유 한 줄, 없으면 None)은 줄 때만 기록한다.
    4~11장이 같은 형식으로 한 줄씩 더하고 12장이 읽는다
    """
    path = path or config.SAVED_DIR / VERDICT_FILE
    record = {
        "part": part, "chapter": chapter, "task": task,
        "table": table.to_dict(orient="records"),
        "checks": checks or [],
        "verdict": verdict, "interview": interview,
        "date": datetime.date.today().isoformat(),
        "models": models, "versions": package_versions(), "data": data,
    }
    if revisit is not None:  # 판정 세 마디의 셋째 줄과 주의 한 줄
        record["revisit"] = revisit
        record["caveat"] = caveat
    lines = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            old = json.loads(line)
            if (old["part"], old["chapter"]) != (part, chapter):
                lines.append(line)
    lines.append(json.dumps(record, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"판정 기록: {path.name} {len(lines)}줄째({part}부 {chapter}장)")
    return record


def read_verdicts(path=None):
    """판정 기록을 표로 읽는다(앞 판정을 받는 장과 12장이 쓴다)"""
    path = path or config.SAVED_DIR / VERDICT_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line])
