from review_kit import defect_recall, wafer_predict

# 저장 응답(키 없이)으로 검증 90장을 zero-shot·few-shot 한 번씩 채점
y90 = y[valid_90]
valid_scores = {}
for kind, shots in [("zero-shot", None), ("few-shot", examples)]:
    answers = wafer_predict(maps, valid_90, shots, cache="ch05-valid")
    valid_scores[kind] = defect_recall(y90, answers["pred"])
    per_image = answers["image_tokens"].sum() / len(answers) / (
        1 if shots is None else len(shots) + 1)
    print(f"{kind}: 결함 8종 평균 재현율 {valid_scores[kind]:.3f}, "
          f"한 번 입력 {answers['input_tokens'].mean():,.0f}토큰"
          f"(그림 한 장 {per_image:,.0f}토큰)")
# 다른 모델과 같은 규칙: 검증 세트 주 지표가 높은 쪽(같으면 zero)
chosen = max(valid_scores, key=valid_scores.get)
shots = None if chosen == "zero-shot" else examples
print("테스트로 갈 방식:", chosen)
