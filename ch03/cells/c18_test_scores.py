import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from review_kit import score_table

# 테스트 세트는 여기서 한 번: 기준선, 전통 ML 대표, MLP 세 개
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
models = {"기준선": baseline, best_name: best}
mlp_names = {f"MLP seed {s}": s for s in mlps}
models.update({name: mlps[s] for name, s in mlp_names.items()})
cuts = {"기준선": 0.5, best_name: best_cut}
cuts.update({f"MLP seed {s}": c for s, c in mlp_cuts.items()})
final = score_table(models, X_test, y_test, cuts)
# 전통 ML 흔들림: 학습+검증을 5조각으로 나눠 조각마다 1,000건당 비용
X_both = pd.concat([X_train, X_valid])
y_both = pd.concat([y_train, y_valid])
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_costs, fold_probas = [], []  # 확률은 c21이 다시 씀
for fit_rows, eval_rows in folds.split(X_both, y_both):
    model = clone(best)  # 같은 설정, 아직 배우지 않은 모델
    model.fit(X_both.iloc[fit_rows], y_both.iloc[fit_rows])
    proba = model.predict_proba(X_both.iloc[eval_rows])[:, 1]
    cost = total_cost(y_both.iloc[eval_rows], proba >= best_cut)
    fold_costs.append(per_1000(cost, len(eval_rows)))
    fold_probas.append((y_both.iloc[eval_rows], proba))
print("전통 ML 조각별 1,000건당 가정 비용(원):",
      ", ".join(f"{c:,}" for c in fold_costs))
