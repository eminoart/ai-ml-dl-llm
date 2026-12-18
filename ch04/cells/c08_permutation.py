# 검증 PC(CPU 4코어)에서 약 15초, 코랩 CPU는 더 걸릴 수 있습니다
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from review_kit import FEATURES, SEED, bar_plot, defect_recall

# 특징 하나씩 값을 섞어 검증 세트 주 지표가 얼마나 떨어지나 5번 잰다
result = permutation_importance(
    hand, X_valid, y_valid, n_repeats=5, random_state=SEED,
    scoring=make_scorer(defect_recall))
perm = pd.Series(result.importances_mean, index=FEATURES)
perm_std = pd.Series(result.importances_std, index=FEATURES)
bar_plot(perm, f"순열 중요도: {hand_name}", error=perm_std,
         xlabel="섞었을 때 검증 세트 결함 8종 평균 재현율 하락")
print(perm.sort_values(ascending=False).round(4).to_string())
