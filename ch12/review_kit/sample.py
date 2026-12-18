"""7장 리뷰 표본: 6장과 같은 나누기 확인, 층화 표본, 어려운 리뷰, 오염 섞기

표본은 모두 seed를 박아 뽑는다. 같은 데이터·같은 seed면 같은 리뷰가
뽑히므로, 저장 응답(LLM)과 저장 예측(6장)을 행 번호(row)로 맞춰 쓴다
"""
import re

import numpy as np
import pandas as pd

from . import config

# 어려운 리뷰 규칙 ①: 역접·조건·비교 표현(세 방법 결과를 보기 전에 정함)
HARD_WORDS = ("지만", "는데", "은데", "인데", "던데", "면", "보다")
HARD_PATTERN = re.compile("|".join(HARD_WORDS))
# 규칙 ②: 6장 형태소 단위 모델의 불만 확률이 이 사이(헷갈린 리뷰)
HARD_PROBA = (0.3, 0.7)


def same_split(test, saved):
    """테스트 세트 행 번호가 6장 저장 예측과 같은 순서인지 확인한다

    다르면(데이터·seed·버전이 바뀜) 멈춘다. 같으면 저장 예측을 test와
    같은 순서로 돌려준다
    """
    rows = test["row"].to_numpy()
    if len(rows) != len(saved) or (rows != saved["row"].to_numpy()).any():
        raise ValueError(
            f"6장과 나누기가 다름: 테스트 {len(rows):,}건, 6장 저장 예측 "
            f"{len(saved):,}건. 리뷰 파일(sha256)·seed·버전을 확인하세요")
    print(f"6장과 같은 나누기: 테스트 {len(rows):,}건의 행 번호가 6장 "
          "저장 예측과 같음")
    return saved.reset_index(drop=True)


def sample_reviews(df, size, seed=config.SEED):
    """불만 비율을 지키며 size건을 뽑는다(원래 표 순서 그대로)"""
    complaint = round(size * df["label"].mean())
    picked = pd.concat([
        df[df["label"] == 1].sample(complaint, random_state=seed),
        df[df["label"] == 0].sample(size - complaint, random_state=seed),
    ])
    return df.loc[df.index.isin(picked.index)]


def is_hard(texts):
    """규칙 ①에 걸리는가(역접·조건·비교 표현이 있는가)"""
    return np.array([bool(HARD_PATTERN.search(t)) for t in texts])


def hard_reviews(test, morph_proba, size=None, seed=config.SEED):
    """어려운 리뷰: 규칙 ①과 ②에 모두 걸린 리뷰에서 불만 비율대로 size건

    morph_proba는 test와 같은 순서의 6장 형태소 모델 불만 확률.
    6장 모델이 헷갈린 리뷰를 고르므로 6장 모델에 불리하게 기운다
    """
    size = size or config.HARD_ROWS
    low, high = HARD_PROBA
    proba = np.asarray(morph_proba)
    rule = is_hard(test["text"]) & (proba >= low) & (proba <= high)
    print(f"규칙 ① 표현 {int(is_hard(test['text']).sum()):,}건 · ①과 ② "
          f"함께 {int(rule.sum()):,}건 → {size}건 뽑음")
    return sample_reviews(test[rule], size, seed)


def mix_test(train, test, size=None, seed=config.SEED):
    """책이 만든 오염: 테스트 리뷰 size건을 학습 표에 섞는다

    돌려주는 것: 섞은 학습 표, 섞인 테스트 리뷰의 위치(불리언, test 순서)
    """
    size = size or config.CONTAM_ROWS
    leaked = test.sample(size, random_state=seed)
    mixed = pd.concat([train, leaked]).sample(frac=1, random_state=seed)
    return mixed, test.index.isin(leaked.index)
