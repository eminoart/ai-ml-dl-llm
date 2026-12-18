# 검증 PC(CPU 4코어) 약 2분
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

V_train, V_valid, V_test = (vectors[rows] for rows in
                            (train_rows, valid_rows, test_rows))
# 특징 벡터 위에 로지스틱 회귀만 배운다(ResNet-18은 그대로 둔다)
transfer_candidates = {
    f"로지스틱(무게 {label})": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight=weight))
    for weight, label in [(None, "없음"), ("balanced", "반비례")]}
transfer_name, transfer_tuned = pick_by_recall(
    transfer_candidates, V_train, y_train, V_valid, y_valid)
transfer = transfer_candidates[transfer_name]
