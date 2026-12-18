from review_kit import (make_prompt, pick_examples, row_to_text,
                        stratified_sample)

# 표 한 행을 '열 이름: 값' 줄 목록으로 바꾼다(정답 열은 넣지 않음)
print(row_to_text(valid.iloc[0]))
# 검증 100건·테스트 300건을 구매 비율을 지켜 뽑는다(seed 고정)
valid_100 = stratified_sample(valid, 100)
test_300 = stratified_sample(test, 300)
print("구매:", valid_100["Revenue"].sum(), "/ 100,",
      test_300["Revenue"].sum(), "/ 300")
# few-shot 예시는 학습 세트에서 구매 4건·안 산 방문 4건
examples = pick_examples(train)
print(make_prompt(X_train.columns))  # zero-shot 프롬프트 머리
few = make_prompt(X_train.columns, examples)
print(f"few-shot 프롬프트 머리: 예시 {len(examples)}건, {len(few):,}자")
