from review_kit import (COUPON_COST, MISSED_LOSS, pick_threshold,
                        threshold_plot)

# predict_proba는 [안 살 확률, 살 확률]을 준다. [:, 1]이 살 확률
proba = logit.predict_proba(X_valid)[:, 1]
# 임곗값을 0.05씩 바꿔 가며 검증 세트 가정 비용이 가장 작은 값을 고른다
logit_cut, cut_table = pick_threshold(y_valid, proba)
threshold_plot(cut_table, logit_cut)
# 확률이 정확하다면 비용만으로 정해지는 임곗값(Elkan 2001)
print("비용 공식:", COUPON_COST / (COUPON_COST + MISSED_LOSS))
