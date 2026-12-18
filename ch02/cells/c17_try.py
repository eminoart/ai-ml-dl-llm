from review_kit import pick_threshold

# 고쳐 보기: 가정 비용을 바꾸면 고르는 임곗값이 달라진다
proba = logit.predict_proba(X_valid)[:, 1]
cut, _ = pick_threshold(y_valid, proba, coupon=5_000, missed=40_000)
