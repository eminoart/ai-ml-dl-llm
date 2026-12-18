"""2·3장 채점: 검수 결과 표, 가정 비용, 임곗값·깊이·모델 고르기"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score)

from . import config
from .model import make_tree
from .report import show

COST = "가정 비용(원)"
FORMATS = {"임곗값": "{:.2f}".format, COST: "{:,}".format,
           "학습 시간(초)": "{:.2f}".format}


def show_scores(table):
    """점수는 소수 셋째 자리, 비용은 쉼표로 출력한다"""
    show(table, formatters=FORMATS, float_format="{:.3f}".format)


def total_cost(y, sent, coupon=None, missed=None):
    """가정 비용: 헛보낸 쿠폰 × 쿠폰 비용 + 놓친 구매 × 손해"""
    coupon = config.COUPON_COST if coupon is None else coupon
    missed = config.MISSED_LOSS if missed is None else missed
    y = np.asarray(y, dtype=bool)
    wasted = (sent & ~y).sum()  # 안 살 사람에게 보낸 쿠폰
    lost = (~sent & y).sum()  # 살 사람인데 안 보냄
    return int(wasted * coupon + lost * missed)


def row_costs(y, sent, coupon=None, missed=None):
    """방문마다의 가정 비용(원) 배열. 합하면 total_cost와 같다"""
    coupon = config.COUPON_COST if coupon is None else coupon
    missed = config.MISSED_LOSS if missed is None else missed
    y, sent = np.asarray(y, dtype=bool), np.asarray(sent, dtype=bool)
    return np.where(sent & ~y, coupon, 0) + np.where(~sent & y, missed, 0)


def score_row(model, X, y, cut=0.5):
    """확률이 임곗값(cut) 이상이면 '산다'(쿠폰 보냄)로 채점한다"""
    proba = model.predict_proba(X)[:, 1]
    sent = proba >= cut
    # 한 명도 '산다'로 안 고르면 정밀도를 0으로 둔다(경고 없이)
    return {
        "임곗값": cut,
        "정확도": accuracy_score(y, sent),
        "정밀도": precision_score(y, sent, zero_division=0),
        "재현율": recall_score(y, sent),
        "F1": f1_score(y, sent, zero_division=0),
        "PR-AUC": average_precision_score(y, proba),
        COST: total_cost(y, sent),
    }


def assumption_line(y):
    """표 아래 작은 줄: 표본 수와 비용 가정"""
    return (f"표본 {len(y):,}건(구매 {int(np.sum(y)):,}건) · 가정: "
            f"쿠폰 {config.COUPON_COST:,}원, "
            f"놓친 구매 {config.MISSED_LOSS:,}원")


def score_table(models, X, y, cuts=None, show=True):
    """모델마다 정확도·정밀도·재현율·F1·PR-AUC·가정 비용 표

    cuts는 {모델 이름: 임곗값}. 없는 모델은 0.5(proba >= 0.5).
    predict와 거의 같음(트리에서 확률이 딱 0.5인 잎은 다름:
    predict는 0.5를 넘어야 '산다'). 3장은 cuts를 늘 직접 준다
    """
    cuts = cuts or {}
    rows = [{"모델": name, **score_row(model, X, y, cuts.get(name, 0.5))}
            for name, model in models.items()]
    table = pd.DataFrame(rows)
    if show:
        show_scores(table)
        print(assumption_line(y))
    return table


def threshold_table(y, proba, coupon, missed, step):
    """임곗값을 step 간격으로 바꿔 가며 잰 표"""
    rows = []
    for i in range(1, round(1 / step)):
        cut = round(i * step, 2)
        sent = proba >= cut
        rows.append({
            "임곗값": cut,
            "보낸 쿠폰": int(sent.sum()),
            "정밀도": precision_score(y, sent, zero_division=0),
            "재현율": recall_score(y, sent),
            COST: total_cost(y, sent, coupon, missed),
        })
    return pd.DataFrame(rows)


def pick_threshold(y, proba, coupon=None, missed=None, step=0.05,
                   show=True):
    """가정 비용이 가장 작은 임곗값과 훑어 본 표를 돌려준다"""
    table = threshold_table(y, proba, coupon, missed, step)
    best = table.loc[table[COST].idxmin()]
    if show:
        show_scores(table)
        print(f"고른 임곗값 {best['임곗값']:.2f}: "
              f"가정 비용 {int(best[COST]):,}원")
    return float(best["임곗값"]), table


def depth_row(depth, columns, X_train, y_train, X_eval, y_eval, name):
    """깊이 하나: 학습 세트로 배우고 채점 세트로 임곗값·비용을 잰다"""
    tree = make_tree(columns, depth).fit(X_train, y_train)
    seen = tree.predict_proba(X_train)[:, 1]
    proba = tree.predict_proba(X_eval)[:, 1]
    cut, _ = pick_threshold(y_eval, proba, show=False)
    return {
        "깊이": depth,
        "학습 PR-AUC": average_precision_score(y_train, seen),
        f"{name} PR-AUC": average_precision_score(y_eval, proba),
        "임곗값": cut,
        COST: total_cost(y_eval, proba >= cut),
    }


def pick_depth(X_train, y_train, X_eval, y_eval, columns=None,
               depths=range(1, 16), name="검증", show=True):
    """가정 비용이 가장 작은 트리 깊이와 그 임곗값, 깊이별 표"""
    columns = X_train.columns if columns is None else columns
    rows = [depth_row(depth, columns, X_train, y_train, X_eval, y_eval,
                      name) for depth in depths]
    table = pd.DataFrame(rows)
    best = table.loc[table[COST].idxmin()]
    if show:
        show_scores(table)
        print(f"고른 깊이 {int(best['깊이'])}, "
              f"임곗값 {best['임곗값']:.2f}: "
              f"{name} 세트 가정 비용 {int(best[COST]):,}원")
    return int(best["깊이"]), float(best["임곗값"]), table


def per_1000(cost, count):
    """가정 비용을 방문 1,000건당으로 바꾼다(표본 크기가 달라도 비교)"""
    return round(cost / count * 1000)


def tune_row(name, model, X_train, y_train, X_valid, y_valid):
    """후보 하나: 학습 세트로 배우고 검증 세트로 임곗값·비용을 잰다"""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    proba = model.predict_proba(X_valid)[:, 1]
    cut, _ = pick_threshold(y_valid, proba, show=False)
    return {
        "모델": name,
        "학습 시간(초)": round(seconds, 2),
        "검증 PR-AUC": average_precision_score(y_valid, proba),
        "임곗값": cut,
        COST: total_cost(y_valid, proba >= cut),
    }


def pick_model(candidates, X_train, y_train, X_valid, y_valid,
               show=True):
    """후보 모델마다 검증 세트 가정 비용을 재고 가장 작은 것을 고른다

    candidates는 {이름: 아직 배우지 않은 모델}. 모델은 제자리에서 배운다.
    돌려주는 것: 고른 이름, 그 임곗값, 후보별 표
    """
    rows = [tune_row(name, model, X_train, y_train, X_valid, y_valid)
            for name, model in candidates.items()]
    table = pd.DataFrame(rows)
    best = table.loc[table[COST].idxmin()]
    if show:
        show_scores(table)
        print(f"고른 모델 {best['모델']}, 임곗값 {best['임곗값']:.2f}: "
              f"검증 세트 가정 비용 {int(best[COST]):,}원")
        print(f"후보 {len(table)}개 학습 시간 합 "
              f"{table['학습 시간(초)'].sum():.1f}초")
    return best["모델"], float(best["임곗값"]), table


def scores_path(name):
    """저장 결과 파일 경로(장 폴더의 saved/)"""
    return config.SAVED_DIR / f"{name}.csv"


def save_scores(table, name="ch02-scores"):
    """검수 결과 표를 CSV로 저장한다(3장이 불러 쓴다)"""
    path = scores_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 소수 여섯째 자리까지 남긴다(끝자리 차이를 막고,
    # 화면의 셋째 자리 반올림은 2장 16단계와 같게)
    table.round(6).to_csv(path, index=False)
    print("저장:", path)
    return path


def load_scores(name="ch02-scores"):
    """저장한 검수 결과 표를 읽어 출력한다"""
    table = pd.read_csv(scores_path(name))
    show_scores(table)
    return table


def costs_at(y_valid, p_valid, pairs, coupon=None, missed=None):
    """가정 비용을 바꿔 다시 채점한다(다시 학습하지 않음)

    검증 세트 확률(p_valid)로 새 가정의 임곗값을 다시 고르고,
    pairs의 (정답, 확률)마다 1,000건당 가정 비용을 잰다.
    돌려주는 것: 고른 임곗값, pairs 순서대로 1,000건당 비용 목록
    """
    cut, _ = pick_threshold(y_valid, np.asarray(p_valid), coupon,
                            missed, show=False)
    costs = [per_1000(total_cost(y, np.asarray(p) >= cut, coupon,
                                 missed), len(y)) for y, p in pairs]
    return cut, costs


# 4장 웨이퍼 패턴 분류(정상 0번 + 결함 8종 1~8번)
RECALL = "결함 8종 평균 재현율"
FALSE_ALARM = "정상→불량 비율"
DEFECTS = list(range(1, len(config.WAFER_CLASSES)))


def defect_recall(y, pred):
    """결함 8종마다 재현율을 재서 평균(정상은 빼고, 패턴마다 같은 무게)"""
    return recall_score(y, pred, labels=DEFECTS, average="macro",
                        zero_division=0)


def false_alarm(y, pred):
    """정상 웨이퍼를 어느 결함으로든 보낸 비율"""
    y, pred = np.asarray(y), np.asarray(pred)
    return float((pred[y == 0] != 0).mean())


def wafer_scores(y, pred):
    """주 지표(결함 8종 평균 재현율)와 보조 지표 둘"""
    return {RECALL: defect_recall(y, pred),
            FALSE_ALARM: false_alarm(y, pred),
            "정확도": accuracy_score(y, pred)}


def class_recall(y, preds, show=True):
    """패턴마다 재현율 표. preds는 {방법 이름: 예측}

    마지막 줄은 결함 8종 평균(정상 줄은 평균에 넣지 않는다)
    """
    names = config.WAFER_CLASSES
    y = np.asarray(y)
    table = pd.DataFrame({"패턴": names,
                          "장 수": np.bincount(y, minlength=len(names))})
    for method, pred in preds.items():
        table[method] = recall_score(y, pred, labels=range(len(names)),
                                     average=None, zero_division=0)
    mean = {"패턴": "평균(결함 8종)", "장 수": int(table["장 수"][1:].sum())}
    mean.update({m: defect_recall(y, p) for m, p in preds.items()})
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    if show:
        show_scores(table)
    return table


def fit_row(name, model, X_train, y_train, X_valid, y_valid):
    """후보 하나: 학습 세트로 배우고 검증 세트로 잰다"""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    return {"모델": name, "학습 시간(초)": round(seconds, 2),
            **wafer_scores(y_valid, model.predict(X_valid))}


def pick_by_recall(candidates, X_train, y_train, X_valid, y_valid,
                   show=True):
    """후보마다 검증 세트 결함 8종 평균 재현율을 재고 가장 큰 것을 고른다

    candidates는 {이름: 아직 배우지 않은 모델}. 모델은 제자리에서 배운다.
    돌려주는 것: 고른 이름, 후보별 표
    """
    rows = [fit_row(name, model, X_train, y_train, X_valid, y_valid)
            for name, model in candidates.items()]
    table = pd.DataFrame(rows)
    best = table.loc[table[RECALL].idxmax()]
    if show:
        show_scores(table)
        print(f"고른 모델 {best['모델']}: 검증 세트 {RECALL} "
              f"{best[RECALL]:.3f}")
        print(f"후보 {len(table)}개 학습 시간 합 "
              f"{table['학습 시간(초)'].sum():.1f}초")
    return best["모델"], table
