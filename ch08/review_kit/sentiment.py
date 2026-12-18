"""6장 불만 리뷰 고르기: 가정 비용 채점, 임곗값, 단어 빈도 모델, 설명

가정 비용 = 잘못 올린 리뷰 × 검토 비용 + 놓친 불만 × 손해(1부와 같은
꼴, 금액은 config.REVIEW_COST·MISSED_COMPLAINT). 리뷰 1,000건당으로 잰다
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import (CountVectorizer,
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from . import config
from .report import show
from .score import per_1000, total_cost

COST = "1,000건당 가정 비용(원)"
# 확률 임곗값 후보(0.05 간격)와 단어 목록 점수(불만 − 아님) 후보
PROB_CUTS = tuple(round(i * 0.05, 2) for i in range(1, 20))
WORD_CUTS = (-2, -1, 0, 1, 2, 3)
C_VALUES = (0.3, 1.0, 3.0)  # 규제 세기의 역수 후보(작을수록 세게 누름)
FORMATS = {"재현율": "{:.3f}".format, "정밀도": "{:.3f}".format,
           COST: "{:,}".format}


def review_cost(y, flagged, review=None, missed=None):
    """가정 비용(원): 잘못 올린 리뷰 × 검토 비용 + 놓친 불만 × 손해"""
    review = config.REVIEW_COST if review is None else review
    missed = config.MISSED_COMPLAINT if missed is None else missed
    return total_cost(y, np.asarray(flagged, dtype=bool), review, missed)


def cost_1000(y, flagged, review=None, missed=None):
    """리뷰 1,000건당 가정 비용(원)"""
    return per_1000(review_cost(y, flagged, review, missed), len(y))


def flag_scores(y, flagged):
    """올린 리뷰 수와 불만 재현율·정밀도"""
    y = np.asarray(y, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    hit = int((y & flagged).sum())
    return {"올린 리뷰": int(flagged.sum()),
            "재현율": hit / max(int(y.sum()), 1),
            "정밀도": hit / max(int(flagged.sum()), 1)}


def cut_table(y, score, cuts=PROB_CUTS, review=None, missed=None):
    """임곗값 후보마다(점수가 임곗값 이상이면 '불만'으로 올림) 잰 표"""
    score = np.asarray(score)
    rows = []
    for cut in cuts:
        flagged = score >= cut
        rows.append({"임곗값": cut, **flag_scores(y, flagged),
                     COST: cost_1000(y, flagged, review, missed)})
    return pd.DataFrame(rows)


def pick_cut(y, score, cuts=PROB_CUTS, review=None, missed=None):
    """가정 비용이 가장 작은 임곗값과 훑어 본 표(같으면 앞의 값)"""
    table = cut_table(y, score, cuts, review, missed)
    return cuts[int(table[COST].idxmin())], table


def make_model(C=1.0, counts=False):
    """띄어 쓴 글 → 단어 빈도 표(TF-IDF) → 로지스틱 회귀

    글은 이미 나눌 단위대로 띄어 썼으므로 띄어쓰기로만 자른다.
    5건 미만 리뷰에 나온 말은 버린다. counts=True면 TF-IDF 대신
    개수만 센 표(BoW)
    """
    kind = CountVectorizer if counts else TfidfVectorizer
    vectorizer = kind(tokenizer=str.split, token_pattern=None,
                      lowercase=False, min_df=5)
    return make_pipeline(vectorizer,
                         LogisticRegression(C=C, max_iter=1000))


def fit_text_model(X_train, y_train, X_valid, y_valid, counts=False,
                   show_table=True):
    """C 후보마다 배우고, 검증 세트 가정 비용이 가장 작은 모델을 고른다

    C마다 임곗값도 검증 세트에서 고른 뒤의 비용으로 견준다(1부와 같음).
    돌려주는 것: 고른 모델, 그 임곗값, 후보별 표
    """
    rows, fitted = [], []
    for C in C_VALUES:
        start = time.perf_counter()
        model = make_model(C, counts).fit(X_train, y_train)
        seconds = time.perf_counter() - start
        cut, table = pick_cut(y_valid, model.predict_proba(X_valid)[:, 1])
        rows.append({"C": C, "어휘 수": len(model[0].vocabulary_),
                     "학습 시간(초)": round(seconds, 1), "임곗값": cut,
                     COST: int(table[COST].min())})
        fitted.append((model, cut))
    table = pd.DataFrame(rows)
    best = int(table[COST].idxmin())
    if show_table:
        show(table, formatters={COST: "{:,}".format})
        print(f"고른 C {C_VALUES[best]}, 임곗값 {fitted[best][1]:.2f}: "
              f"검증 세트 1,000건당 {table[COST][best]:,}원")
    return fitted[best][0], fitted[best][1], table


def fold_costs(model, X, y, cut, review=None, missed=None):
    """흔들림 범위: 학습+검증을 5조각, 조각마다 1,000건당 가정 비용

    4조각으로 배우고 남은 조각을 같은 임곗값으로 잰다(1부와 같음).
    model이 None이면(단어 목록) 배우지 않고 X를 점수로 쓴다.
    돌려주는 것: 조각별 비용, 조각별 (정답, 점수)(고쳐 보기가 다시 씀)
    """
    X, y = np.asarray(X), np.asarray(y)
    folds = StratifiedKFold(n_splits=5, shuffle=True,
                            random_state=config.SEED)
    costs, scores = [], []
    for fit_rows, eval_rows in folds.split(X, y):
        if model is None:
            score = X[eval_rows]
        else:
            fold_model = clone(model).fit(X[fit_rows], y[fit_rows])
            score = fold_model.predict_proba(X[eval_rows])[:, 1]
        costs.append(cost_1000(y[eval_rows], score >= cut, review,
                               missed))
        scores.append((y[eval_rows], score))
    return costs, scores


def word_weights(model, count=10):
    """불만 쪽·아닌 쪽으로 계수가 가장 큰 말 count개씩"""
    words = model[0].get_feature_names_out()
    coef = model[-1].coef_[0]
    order = np.argsort(coef)
    picks = list(order[::-1][:count]) + list(order[:count])
    return pd.DataFrame({
        "쪽": ["불만"] * count + ["아님"] * count,
        "말": words[picks], "계수": coef[picks].round(3)})


def word_contrib(model, text):
    """글 하나의 단어별 기여 = 그 말의 TF-IDF 값 × 계수

    모두 더하고 절편을 더하면 로지스틱 회귀의 점수(log-odds)가 된다.
    어휘에 없는 말(5건 미만)은 빠진다. 기여가 큰 순서(절댓값)
    """
    row = model[0].transform([text])
    words = model[0].get_feature_names_out()[row.indices]
    values = row.data * model[-1].coef_[0][row.indices]
    contrib = pd.Series(values, index=words)
    return contrib.sort_values(key=abs, ascending=False)


def total_contrib(model, texts, count=10, tags=None):
    """여러 글에서 말마다 기여를 모두 더한 값, 큰 순서 count개

    tags를 주면 그 품사의 말(형태소 단위 '형태/품사')만 남긴다
    """
    rows = model[0].transform(list(texts))
    total = np.asarray(rows.multiply(model[-1].coef_[0]).sum(axis=0))[0]
    total = pd.Series(total, index=model[0].get_feature_names_out())
    if tags is not None:
        kinds = [word.rsplit("/", 1)[-1].split("-")[0]
                 for word in total.index]
        total = total[[kind in tags for kind in kinds]]
    return total.nlargest(count)


def suspect_reviews(y, preds, proba, sure=0.9):
    """라벨 의심 규칙 ①: 세 단계가 모두 별점과 다른 답이고,
    형태소 단위 모델이 확신(불만 확률 sure 이상 또는 1-sure 이하)

    돌려주는 것: 해당 위치(테스트 세트 안의 순서)
    """
    y = np.asarray(y)
    wrong = np.all([np.asarray(p) != y for p in preds.values()], axis=0)
    proba = np.asarray(proba)
    sure_rows = (proba >= sure) | (proba <= 1 - sure)
    return np.flatnonzero(wrong & sure_rows)
