from review_kit import make_boosting, make_forest, make_tree, pick_model

cols = X_train.columns
# 2장에서 고른 트리(깊이 6) + 랜덤 포레스트 3개 + 부스팅 4개
candidates = {"결정 트리(깊이 6)": make_tree(cols, 6)}
for depth in (6, 10, None):
    label = depth or "제한 없음"
    candidates[f"랜덤 포레스트(깊이 {label})"] = make_forest(cols, depth)
for rate in (0.05, 0.1):
    for leaves in (15, 31):
        name = f"부스팅(학습률 {rate}, 잎 {leaves})"
        candidates[name] = make_boosting(cols, rate, leaves)
# 모두 학습 세트로 배우고, 검증 세트로 임곗값·가정 비용을 잰다
best_name, best_cut, tuned = pick_model(
    candidates, X_train, y_train, X_valid, y_valid)
best = candidates[best_name]  # 전통 ML 대표. 테스트 세트는 나중에 한 번
