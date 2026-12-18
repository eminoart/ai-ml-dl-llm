import shap
from review_kit import shap_one

# 검증 세트에서 대표 모델이 살 확률을 가장 높게 본 방문 한 건을 고른다
proba = best.predict_proba(X_valid)[:, 1]
row_id = X_valid.index[proba.argmax()]
print(f"고른 방문: 행 {row_id}, 살 확률 {proba.max():.3f}, "
      f"실제 구매 {y_valid[row_id]}")
# 기준값(평균 살 확률)에서 열마다 얼마나 올리고 내렸나
one = shap_one(best, X_valid, row_id)
print(f"기준값 {one.base_values:.3f} + 열별 합 {one.values.sum():.3f}")
shap.plots.waterfall(one, max_display=10)
