# c12_live
from review_kit.llm import find_key

# 키가 있으면 t2 한 편만 실제로 묻는다(저장하지 않음)
if find_key():
    live = llm_find_events(["t2"], live=1, video=paths.get)
    kept = answers.query("video == 't2' and run == 1").iloc[0]
    print(f"보낸 영상이 책과 같은 파일: "
          f"{live['video_sha'][0] == kept['video_sha']}")
    print(f"찾은 장면 {len(live['scenes'][0])}개(저장 응답 1회차 "
          f"{len(kept['scenes'])}개)")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
