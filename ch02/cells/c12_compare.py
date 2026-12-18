from review_kit import score_table

# 세 모델을 검증 세트에서, 각자 검증 세트로 고른 임곗값으로 채점한다
models = {"기준선": baseline, "로지스틱 회귀": logit, "결정 트리": tree}
cuts = {"로지스틱 회귀": logit_cut, "결정 트리": tree_cut}
compare = score_table(models, X_valid, y_valid, cuts)
best = compare.loc[compare["가정 비용(원)"].idxmin(), "모델"]
print("검증 세트 가정 비용이 가장 작은 모델:", best)
