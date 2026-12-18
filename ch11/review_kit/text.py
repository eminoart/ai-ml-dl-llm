"""6장 상품 리뷰: 받기·점검·중복 정리·나누기, 나누는 단위, 단어 목록

데이터: bab2min/corpus sentiment/naver_shopping.txt(저장소 README 표기
Public Domain, 원 리뷰 글의 권리는 확인하지 못함). 파일은 저장소에
넣지 않고 커밋을 박은 주소에서 받는다
"""
import collections
import gzip
import re
import time
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .colab import DRIVE_ROOT, in_colab
from .report import show
from .split import split_three
from .wafer import cache_place, download, file_sha256

REVIEW_FILE = "naver_shopping.txt"
# 개인정보·상품명으로 보일 수 있는 부분(출력할 때 ○로 가린다)
PRIVATE = re.compile(r"\S+@\S+|https?://\S+|www\.\S+|\d{3,}|"
                     r"[A-Za-z]{2,}")


def review_folder():
    """받은 리뷰·형태소 캐시를 둘 폴더. 코랩 드라이브가 있으면 드라이브"""
    drive = DRIVE_ROOT / "MyDrive"
    if in_colab() and drive.exists():
        folder = drive / config.DRIVE_FOLDER / "ch06"
    else:
        folder = Path.cwd() / "data"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def check_review_sha(path):
    """받은 파일의 지문을 책 값과 견준다. 다르면 멈춘다"""
    found = file_sha256(path)
    if found != config.REVIEW_SHA256:
        raise ValueError(
            f"sha256 다름: 받은 파일 {found[:12]}…, 책 "
            f"{config.REVIEW_SHA256[:12]}…. 받다가 깨졌을 수 있으니 "
            f"{path}을 지우고 이 셀을 다시 실행하세요")
    print(f"sha256 같음: {found[:12]}…(책이 받은 파일과 같음)")


def fetch_reviews(folder=None):
    """리뷰 파일을 받는다(이미 있으면 건너뜀). 파일 경로를 돌려준다"""
    folder = folder or review_folder()
    path = folder / REVIEW_FILE
    if not path.exists():
        start = time.perf_counter()
        print("받는 중(약 20MB):", config.REVIEW_URL)
        try:
            download(config.REVIEW_URL, path, config.REVIEW_TIMEOUT)
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(
                "리뷰를 받지 못함: 인터넷 연결을 확인하고 이 셀을 다시 "
                "실행. 계속 안 되면 raw.githubusercontent.com이 열리는지 "
                f"확인 ({error})") from None
        print(f"받기 {time.perf_counter() - start:.1f}초")
    else:
        print(f"받아 둔 파일 읽기({cache_place(path)})")
    check_review_sha(path)
    return path


def load_reviews(folder=None):
    """리뷰를 표로 읽는다. 칸: row(파일 줄 번호)·star·text·label

    label은 별점 1~2점이면 1(불만), 4~5점이면 0(불만 아님).
    3점은 빼고 몇 건 뺐는지 출력한다(배포처가 이미 빼서 0건)
    """
    path = fetch_reviews(folder)
    df = pd.read_csv(path, sep="\t", header=None, names=["star", "text"],
                     quoting=3, dtype={"star": int, "text": str},
                     keep_default_na=False)
    df.insert(0, "row", np.arange(len(df)))
    middle = df["star"] == 3
    print(f"리뷰 {len(df):,}건 · 별점 3점 {int(middle.sum()):,}건 뺌")
    df = df[~middle].reset_index(drop=True)
    df["label"] = df["star"].isin(config.COMPLAINT_STARS).astype(int)
    return df


def side_conflicts(df):
    """같은 글인데 별점 쪽(불만/아님)이 다른 줄의 위치(불리언)"""
    sides = df.groupby("text")["label"].transform("nunique")
    return (sides > 1).to_numpy()


def text_checks(df, short=10):
    """텍스트 점검표: 글자 수·짧은 글·빈 글·중복·같은 글 다른 별점 쪽"""
    length = df["text"].str.len()
    q1, mid, q3 = length.quantile([0.25, 0.5, 0.75])
    same = df["text"].duplicated(keep=False)
    conflict = side_conflicts(df)
    rows = [
        ("글자 수(사분위)", f"{q1:.0f} / {mid:.0f} / {q3:.0f}",
         f"최대 {length.max()}자"),
        (f"{short}자 이하", f"{(length <= short).mean():.1%}",
         "짧아도 지우지 않음"),
        ("빈 글", f"{int((length == 0).sum())}건", ""),
        ("같은 글 중복", f"{int(df['text'].duplicated().sum())}건",
         "하나만 남김"),
        ("같은 글 다른 별점 쪽", f"{int(conflict.sum())}줄"
         f"(글 {df.loc[conflict, 'text'].nunique()}개)",
         "정답이 엇갈려 모두 뺌"),
    ]
    table = pd.DataFrame(rows, columns=["항목", "값", "메모"])
    show(table)
    print(f"같은 글이 두 번 이상 나온 줄 {int(same.sum())}줄")
    return table


def drop_duplicates(df):
    """같은 글은 하나만 남기고, 별점 쪽이 엇갈린 글은 모두 뺀다"""
    conflict = side_conflicts(df)
    clean = df[~conflict].drop_duplicates("text")
    print(f"중복 정리: {len(df):,} → {len(clean):,}건"
          f"(엇갈린 글 {int(conflict.sum())}줄 뺌)")
    return clean.reset_index(drop=True)


def split_reviews(df):
    """1장과 같은 60/20/20 층화 나누기(seed 42)"""
    parts = split_three(df, "label", config.SEED, stratify=True)
    for name, part in zip(("학습", "검증", "테스트"), parts):
        print(f"{name} {len(part):,}건, 불만 비율 "
              f"{part['label'].mean():.2%}")
    return parts


def top_words(texts, count=30):
    """띄어쓰기 단위로 나눠 가장 자주 나온 말 count개"""
    counter = collections.Counter()
    for text in texts:
        counter.update(text.split())
    return [word for word, _ in counter.most_common(count)]


def morph_text(tokens):
    """형태소 분석 결과 한 건을 '형태/품사' 띄어 쓴 글로

    여러 낱말로 된 고유 명사(형태 안에 빈칸)는 빈칸을 _로 바꾼다
    """
    return " ".join(f"{t.form.replace(' ', '_')}/{t.tag}"
                    for t in tokens)


def analyze(texts, kiwi):
    """여러 리뷰를 한 번에 형태소로 나눈다(목록을 통째로 넘겨야 빠름)"""
    return [morph_text(tokens) for tokens in kiwi.tokenize(list(texts))]


def morph_cache_path(folder=None):
    """형태소 캐시 파일. kiwipiepy 버전이 바뀌면 다른 파일을 쓴다"""
    from kiwipiepy import __version__ as version

    folder = folder or review_folder()
    return folder / f"naver_shopping-morph-kiwi{version}.txt.gz"


def read_morph_cache(path):
    """캐시 줄 목록. 없거나 깨졌으면(잘린 gz 등) None"""
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return file.read().split("\n")
    except (EOFError, OSError) as error:
        print(f"경고: 형태소 캐시가 깨져 다시 분석({error})")
        return None


def write_morph_cache(path, lines):
    """임시 이름에 다 쓴 뒤 이름을 바꾼다(끊겨도 반쯤 쓴 캐시가 안 남음)"""
    part = path.with_name(path.name + ".part")
    try:
        with gzip.open(part, "wt", encoding="utf-8") as file:
            file.write("\n".join(lines))
    except OSError:
        part.unlink(missing_ok=True)
        raise
    part.replace(path)


def load_morphs(df, kiwi, folder=None):
    """df 줄 순서대로 형태소 글 목록. 캐시가 없으면 분석해 남긴다

    캐시 한 줄 = df 한 줄의 분석 결과. 줄 수가 다르면 다시 분석한다
    """
    path = morph_cache_path(folder)
    lines = read_morph_cache(path)
    if lines is not None:
        if len(lines) == len(df):
            print(f"형태소 캐시 읽기({cache_place(path)}): {path.name}")
            return lines
        print("캐시 줄 수가 달라 다시 분석")
    start = time.perf_counter()
    lines = analyze(df["text"], kiwi)
    print(f"형태소 분석 {len(lines):,}건: "
          f"{time.perf_counter() - start:.1f}초")
    write_morph_cache(path, lines)
    print(f"캐시 저장({cache_place(path)}): {path.name}")
    return lines


def forms(morphs):
    """'좋/VA 어요/EF' → {'좋', '어요'}(품사를 뗀 형태 모음)"""
    return {token.rsplit("/", 1)[0] for token in morphs.split()}


def lexicon_hits(text, mode="부분 문자열", lexicon=None):
    """글 하나에서 걸린 단어(쪽마다 목록)

    mode가 '부분 문자열'이면 글 안에 그 글자가 들어 있으면 걸린다.
    '형태소 일치'면 text가 형태소 글이고 형태가 같아야 걸린다
    """
    lexicon = lexicon or config.LEXICON
    pool = forms(text) if mode == "형태소 일치" else text
    return {side: [word for word in words if word in pool]
            for side, words in lexicon.items()}


def lexicon_score(texts, mode="부분 문자열", lexicon=None):
    """리뷰마다 불만 쪽 단어 수 − 아닌 쪽 단어 수(단어마다 있으면 1)"""
    scores = []
    for text in texts:
        hits = lexicon_hits(text, mode, lexicon)
        scores.append(len(hits["불만"]) - len(hits["아님"]))
    return np.array(scores)


# 참고 줄용 품사 거르기: 일반·고유 명사, 동사·형용사·보조 용언 어간,
# 일반 부사, 어근만 남기고 부정 표현(안·못·않)은 꼭 남긴다
KEEP_TAGS = {"NNG", "NNP", "VV", "VA", "VX", "MAG", "XR"}
NEGATIONS = {"안", "못", "않"}


def keep_tags(morphs, tags=None):
    """형태소 글에서 고른 품사(와 부정 표현)만 남긴다"""
    tags = tags or KEEP_TAGS
    kept = []
    for token in morphs.split():
        form, tag = token.rsplit("/", 1)
        if tag.split("-")[0] in tags or form in NEGATIONS:
            kept.append(token)
    return " ".join(kept)


def substring_only(texts, morphs, lexicon=None):
    """단어마다 '부분 문자열로는 걸리고 형태소로는 안 걸린' 리뷰 수"""
    lexicon = lexicon or config.LEXICON
    words = [w for side in ("불만", "아님") for w in lexicon[side]]
    counts = dict.fromkeys(words, 0)
    for text, morph in zip(texts, morphs):
        parts = forms(morph)
        for word in words:
            if word in text and word not in parts:
                counts[word] += 1
    return pd.Series(counts).sort_values(ascending=False)


def mask(text, width=40):
    """출력용: 숫자·영문·주소를 ○로 가리고 width자에서 자른다"""
    text = PRIVATE.sub("○", text)
    return text if len(text) <= width else text[: width - 1] + "…"
