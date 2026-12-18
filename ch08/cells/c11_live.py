from review_kit.llm import find_key

# 키가 있으면 테스트 앞 5건만 실제로 묻는다(저장하지 않음)
first5 = test_ids[:5]
where = dict(zip(ids, range(len(ids))))  # 녹음 id → clips의 줄 번호
if find_key():
    live = llm_audio(first5, cache="ch08-test", live=5,
                     sound=lambda clip_id: clips[where[clip_id]])
    kept = llm_audio(first5, cache="ch08-test")
    moved = int((live["answer"] != kept["answer"]).sum())
    print(f"저장 응답(1회차)과 다른 답 {moved}건 / {len(first5)}건")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
