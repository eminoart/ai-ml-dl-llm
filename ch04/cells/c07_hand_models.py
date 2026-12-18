from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from review_kit import SEED, fit_row, pick_by_recall

# 숲·부스팅 × 불균형 처리 두 가지(없음 / 패턴 수에 반비례)
candidates = {}
for weight, label in [(None, "없음"), ("balanced", "반비례")]:
    candidates[f"랜덤 포레스트(무게 {label})"] = RandomForestClassifier(
        class_weight=weight, random_state=SEED)
    candidates[f"부스팅(무게 {label})"] = HistGradientBoostingClassifier(
        class_weight=weight, random_state=SEED)
# 학습 세트로 배우고 검증 세트의 결함 8종 평균 재현율로 고른다
hand_name, tuned = pick_by_recall(candidates, X_train, y_train,
                                  X_valid, y_valid)
hand = candidates[hand_name]  # 손 특징 대표. 테스트 세트는 나중에 한 번
# 참고: 손 특징 없이 32×32 = 1,024칸을 그대로 넣은 숲(고르지 않음)
pixels = maps.reshape(len(maps), -1)
pixel = fit_row("랜덤 포레스트(픽셀 1,024칸)",
                RandomForestClassifier(random_state=SEED),
                pixels[train_rows], y_train,
                pixels[valid_rows], y_valid)
print({k: round(v, 3) if isinstance(v, float) else v
       for k, v in pixel.items()})
