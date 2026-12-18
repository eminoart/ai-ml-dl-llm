"""3장 설명 가능성: 원-핫 열을 원래 열로 다시 묶기, 한 고객 SHAP"""
import numpy as np
import pandas as pd

from .model import CATEGORY_COLUMNS


def source_column(name, columns):
    """바뀐 열 이름(Month_Nov)의 원래 열 이름(Month)"""
    if name in columns:
        return name
    for column in CATEGORY_COLUMNS:
        if column in columns and name.startswith(column + "_"):
            return column
    raise KeyError(f"원래 열을 찾지 못함: {name}")


def by_column(values, names, columns):
    """바뀐 열마다의 값을 원래 열마다 더한다(원-핫 열은 합침)"""
    groups = [source_column(name, columns) for name in names]
    summed = pd.Series(values, index=names).groupby(groups).sum()
    return summed.reindex(columns)


def impurity_importance(pipeline, columns):
    """트리가 스스로 매긴 중요도(불순도 기반)를 원래 열 단위로"""
    names = pipeline[0].get_feature_names_out()
    model = pipeline[-1]
    return by_column(model.feature_importances_, names, columns)


def shap_unit(pipeline, row, total):
    """기준값 + 열별 합(total)이 모델의 살 확률과 맞는지 확인한다

    랜덤 포레스트면 단위가 확률이라 total이 곧 살 확률,
    부스팅이면 log-odds라 시그모이드를 씌워야 살 확률이 된다
    """
    proba = pipeline.predict_proba(row)[0, 1]
    if abs(total - proba) < 1e-6:
        return "확률"
    if abs(1 / (1 + np.exp(-total)) - proba) < 1e-6:
        print("이 모델의 SHAP 단위는 log-odds(시그모이드를 씌우면 확률)")
        return "log-odds"
    raise ValueError(f"SHAP 합 {total:.6f}이 살 확률 {proba:.6f}과 "
                     "확률로도 log-odds로도 맞지 않음")


def shap_one(pipeline, X, row_id):
    """방문 한 건의 SHAP 값(원래 열 단위)을 shap.Explanation으로

    이진 분류는 살 쪽(1번 클래스) 값을 쓴다. 기준값 + 열마다의 값을
    모두 더하면 모델 출력이 된다. 랜덤 포레스트면 단위가 확률,
    부스팅이면 log-odds다(shap_unit이 확인한다)
    """
    import shap

    row = X.loc[[row_id]]
    prep, model = pipeline[0], pipeline[-1]
    names = prep.get_feature_names_out()
    explainer = shap.TreeExplainer(model)
    result = explainer(pd.DataFrame(prep.transform(row), columns=names))
    values, base = result.values[0], result.base_values[0]
    if values.ndim == 2:  # (열, 클래스) 모양이면 살 확률 쪽만
        values, base = values[:, 1], base[1]
    shap_unit(pipeline, row, float(base + values.sum()))
    grouped = by_column(values, names, list(X.columns))
    return shap.Explanation(values=grouped.to_numpy(),
                            base_values=float(base),
                            data=row.iloc[0].to_numpy(dtype=object),
                            feature_names=list(X.columns))


def top_column_counts(answers, columns):
    """LLM 답의 top_columns에 열마다 몇 번 나왔나(답 수로 나눈 비율)"""
    counts = pd.Series(0, index=columns, dtype=float)
    for tops in answers.dropna():
        for name in tops:
            counts[name] += 1
    return counts / max(len(answers.dropna()), 1)


def near_zero_share(answers, importance, limit=0.005):
    """순열 중요도가 limit 미만인 열을 근거로 하나라도 든 답의 비율"""
    weak = set(importance[importance < limit].index)
    picked = [bool(weak & set(tops)) for tops in answers.dropna()]
    return float(np.mean(picked)) if picked else 0.0, sorted(weak)
