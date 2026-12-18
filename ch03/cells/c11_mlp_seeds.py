import pandas as pd
from review_kit import pick_threshold, total_cost, train_mlp

# seed만 바꿔 세 번 배운다. 흔들림 폭을 재려고(판정 규칙)
mlps, mlp_cuts, rows = {}, {}, []
for seed in (42, 43, 44):
    model = train_mlp(X_train, y_train, X_valid, y_valid, seed=seed)
    proba = model.predict_proba(X_valid)[:, 1]
    mlp_cuts[seed], _ = pick_threshold(y_valid, proba, show=False)
    mlps[seed] = model
    rows.append({"seed": seed, "최저 에폭": model.best_epoch,
                 "학습(초)": round(model.seconds, 1),
                 "임곗값": mlp_cuts[seed],
                 "검증 가정 비용(원)":
                     total_cost(y_valid, proba >= mlp_cuts[seed])})
won = {"검증 가정 비용(원)": "{:,}".format}
print(pd.DataFrame(rows).to_string(index=False, formatters=won))
