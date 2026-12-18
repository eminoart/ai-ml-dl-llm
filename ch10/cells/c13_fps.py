# c13_fps
# 짧은 사건(상자 떨어짐 0.5초)이 든 영상 2편만 fps 1 대 5, 각 3회
short = list(config.SHORT_EVENT_VIDEOS)
short_truth = truth_table(short)
short_drops = short_truth.index[short_truth["kind"] == "물건 떨어짐"]
short_seconds = sum(config.VIDEOS[v]["seconds"] for v in short)
by_fps = {}
for fps in (1, config.VIDEO_FPS_HIGH):
    by_fps[fps] = got = llm_find_events(short, runs=3, fps=fps)
    hits, shifts = [], []
    for run in runs:
        f = score_events(llm_events(got, run), short_truth,
                         short_seconds)
        hits.append(str(f["hit"][short_drops].sum()))
        shifts += f["shifts"]
    per_second = got["video_tokens"].sum() / (short_seconds * 3)
    print(f"fps {fps}: 떨어짐 찾음 {' · '.join(hits)}/"
          f"{len(short_drops)}(회차별) · 시작 차이 절댓값 가운데 "
          f"{np.median(np.abs(shifts)):.1f}초 · 영상 1초 "
          f"{per_second:.0f}토큰")
