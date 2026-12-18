# c11_live
from review_kit.llm import find_key

# 키가 있으면 앞 3발화만 실제로 받아쓰게 한다(저장하지 않음)
first3 = list(refs.index[:3])
if find_key():
    live = llm_transcribe(first3, live=3, sound=lambda i: sounds[i])
    kept = run_texts(llm_stt, 1)[first3]
    moved = int((live["text"].to_numpy() != kept.to_numpy()).sum())
    print(f"저장 응답(1회차)과 글자가 다른 받아쓰기 {moved}건 / 3건")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
