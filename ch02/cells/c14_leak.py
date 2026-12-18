from review_kit import load_split, make_logistic, pick_threshold
from review_kit import score_table

# 책이 만든 열까지 남긴 판을 같은 행으로 다시 받는다
full_train, full_valid, _ = load_split(drop=(), show=False)
Xf_train = full_train.drop(columns="Revenue")
Xf_valid = full_valid.drop(columns="Revenue")
column_sets = {
    "모든 열": Xf_train.columns,
    "CheckoutDuration 뺌": X_train.columns,
    "+PageValues 뺌": X_train.columns.drop("PageValues"),
}
models, cuts = {}, {}
for name, columns in column_sets.items():
    # 같은 모델·같은 규칙: 열만 바꾸고 임곗값은 검증 세트로 고른다
    model = make_logistic(columns).fit(Xf_train, y_train)
    proba = model.predict_proba(Xf_valid)[:, 1]
    cuts[name], _ = pick_threshold(y_valid, proba, show=False)
    models[name] = model
leak = score_table(models, Xf_valid, y_valid, cuts)
