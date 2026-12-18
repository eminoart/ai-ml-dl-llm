import pandas as pd
from sklearn.inspection import permutation_importance
from review_kit import SEED

# 열 하나씩 값을 섞어 검증 세트 PR-AUC가 얼마나 떨어지나 10번 잰다
result = permutation_importance(
    best, X_valid, y_valid, n_repeats=10, random_state=SEED,
    scoring="average_precision")
perm = pd.Series(result.importances_mean, index=X_valid.columns)
perm_std = pd.Series(result.importances_std, index=X_valid.columns)
table = pd.DataFrame({"PR-AUC 하락": perm, "표준편차": perm_std})
print(table.sort_values("PR-AUC 하락", ascending=False).round(4))
