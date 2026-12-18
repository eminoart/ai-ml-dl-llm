from sklearn.metrics import average_precision_score
from review_kit import llm_predict, pick_threshold, total_cost

texts = valid_100.apply(row_to_text, axis=1)
y100 = valid_100["Revenue"].to_numpy()
llm_cuts, scored = {}, {}
for kind, shots in [("zero-shot", None), ("few-shot", examples)]:
    answers = llm_predict(texts, shots, cache="ch03-valid")
    prob = answers["buy_prob"].fillna(0).to_numpy()  # 깨진 답은 0
    # 다른 모델과 같은 규칙: 검증 세트에서 가정 비용이 가장 작은 임곗값
    llm_cuts[kind], _ = pick_threshold(y100, prob, show=False)
    scored[kind] = total_cost(y100, prob >= llm_cuts[kind])
    print(f"{kind}: 임곗값 {llm_cuts[kind]:.2f}, PR-AUC "
          f"{average_precision_score(y100, prob):.3f}, "
          f"가정 비용 {scored[kind]:,}원")
# 같은 100건을 전통 ML 대표로 채점한 값(참고)
proba = best.predict_proba(valid_100.drop(columns="Revenue"))[:, 1]
print(f"{best_name}: 가정 비용 {total_cost(y100, proba >= best_cut):,}원")
chosen = min(scored, key=scored.get)
shots = None if chosen == "zero-shot" else examples
print("테스트로 갈 방식:", chosen)
