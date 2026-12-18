"""10장 영상 목록·찾은 구간 저장(저자용, 독자는 실행하지 않는다)

  python make_saved.py videos   # 영상 7편을 만들고 지문을 목록에(몇 초)
  python make_saved.py events   # 움직임·임베딩 구간과 닮음 점수(약 30초)
현재 폴더의 videos/에 합성 영상을 만든다. 셀 c04·c08·c09가 같은 함수로
다시 만들어 견준다. 저장본이 있으면 덮어쓰지 않는다(다시 만들 때는 지움)
"""
import sys

import pandas as pd

from review_kit import config, video


def make_list():
    path = config.SAVED_DIR / video.VIDEO_LIST
    if path.exists():
        sys.exit(f"이미 있음: {path}")
    made = pd.DataFrame([video.make_video(v) for v in config.VIDEOS])
    made.drop(columns="path").to_csv(path, index=False)
    print("저장:", path)


def make_events():
    paths = {v: video.make_video(v)["path"] for v in config.VIDEOS}
    shown, tests = video.video_ids("예시"), video.video_ids("채점")
    truth_shown = video.truth_table(shown)
    seconds = sum(config.VIDEOS[v]["seconds"] for v in shown)
    step = 1 / config.VIDEO_FPS
    shortest = config.MIN_EVENT_SECONDS  # 움직임 규칙만(E7)
    noise, _ = video.pick_noise({v: paths[v] for v in shown},
                                truth_shown, seconds, shortest)
    motion = {v: video.motion_series(paths[v], noise) for v in paths}
    cut, _ = video.pick_cut({v: motion[v] for v in shown}, truth_shown,
                            step, seconds, shortest=shortest)
    video.keep_events("움직임", video.events_table(
        {v: motion[v] for v in tests}, cut, step, shortest))
    scores = video.embed_scores(paths, video.truth_table(list(paths)))
    video.keep_scores(scores)
    cut_e, _ = video.pick_cut(video.by_video(scores, shown), truth_shown,
                              1.0, seconds)
    video.keep_events("임베딩", video.events_table(
        video.by_video(scores, tests), cut_e, 1.0))


if __name__ == "__main__":
    {"videos": make_list, "events": make_events}[sys.argv[1]]()
