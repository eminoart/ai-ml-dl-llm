import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from review_kit import SEED, make_tree

# 학습+검증 세트를 합쳐 구매 비율을 맞춘 5조각으로 나눈다(층화·섞기)
X_both = pd.concat([X_train, X_valid])
y_both = pd.concat([y_train, y_valid])
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
# 조각 하나씩 돌아가며 채점용으로 두고 나머지로 배운다
model = make_tree(X_train.columns, best_depth)
cv = cross_val_score(model, X_both, y_both, cv=folds,
                     scoring="average_precision")
print("조각별 PR-AUC:", cv.round(3))
print(f"최소 {cv.min():.3f} ~ 최대 {cv.max():.3f}")
