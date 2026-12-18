from review_kit.llm import find_key

# 키가 있으면 테스트 표본 10장(패턴마다 1장 남짓)만 실제로 묻는다
few_ids = test_200[::20]
if find_key():
    live = wafer_predict(maps, few_ids, shots, cache="ch05-test",
                         live=len(few_ids))
    kept = wafer_predict(maps, few_ids, shots, cache="ch05-test")
    moved = int((live["pred"] != kept["pred"]).sum())
    print(f"저장 응답(1회차)과 다른 답 {moved}건 / {len(few_ids)}건")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
