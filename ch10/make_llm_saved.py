"""10장 제미나이 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py fps1   # 채점 5편 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py fps5   # 짧은 사건 2편 × 3회
현재 폴더의 videos/에 합성 영상을 만들어 보낸다(같은 각본이면 같은 영상).
saved/llm/ch10-video.jsonl에 없는 것만 실제로 호출해 한 줄씩 더한다
(끊겨도 다시 실행하면 이어 감). 10장 호출 상한(config.VIDEO_CALL_LIMIT,
사전 확인 포함)을 넘을 것 같으면 시작하지 않고, 보내는 중에 닿으면
멈춘다(VideoCallLimitError). 키 값은 출력하지도 저장하지도 않는다
"""
import sys

from review_kit import config, video
from review_kit.classify import read_cache

config.KEY_TIER = config.SAVED_TIER
CACHE = "ch10-video"


def missing(ids, kind, runs):
    """저장 응답에 아직 없는 (영상, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(CACHE)
    return sum((v, kind, run) not in saved
               for v in ids for run in range(1, runs + 1))


def check_limit(planned):
    used = video.video_calls_used()
    print(f"지금까지 {used}번(사전 확인 포함), 이번 {planned}건, "
          f"상한 {config.VIDEO_CALL_LIMIT}번")
    if used + planned > config.VIDEO_CALL_LIMIT:
        sys.exit("호출 상한을 넘음: 저자에게 알림")


def make(ids, fps):
    paths = {v: video.make_video(v)["path"] for v in ids}
    runs = config.VIDEO_LLM_RUNS
    check_limit(missing(ids, f"fps{fps}", runs))
    video.llm_find_events(ids, cache=CACHE, runs=runs, fps=fps,
                          save=True, video=paths.get)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "fps1":
        make(video.video_ids("채점"), 1)
    elif what == "fps5":
        make(list(config.SHORT_EVENT_VIDEOS), config.VIDEO_FPS_HIGH)
    print("10장 총 보낸 횟수(사전 확인 포함):", video.video_calls_used())
