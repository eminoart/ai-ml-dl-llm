from review_kit import score_table

# 두 모델을 검증 세트에서 임곗값 0.5(확률이 0.5인 방문까지 산다로 봄)로 채점한다
models = {"기준선": baseline, "로지스틱 회귀": logit}
scores = score_table(models, X_valid, y_valid)
