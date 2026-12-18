from review_kit.llm import find_key

# 키가 있으면 테스트 표본 앞 5건만 실제로 묻는다(저장하지 않음)
first5 = test_1000["text"].head(5)
if find_key():
    live = llm_reviews(first5, shots, cache="ch07-test", live=5)
    kept = llm_reviews(first5, shots, cache="ch07-test")
    moved = int((live["pred"] != kept["pred"]).sum())
    print(f"저장 응답(1회차)과 다른 답 {moved}건 / {len(first5)}건")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
