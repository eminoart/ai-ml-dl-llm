# c08_motion
from review_kit import motion_plot
from review_kit.video import (events_table, found_text, keep_events,
                              motion_series, pick_cut, pick_noise,
                              score_events)

truth_shown = truth_table(shown)
shown_seconds = sum(config.VIDEOS[v]["seconds"] for v in shown)
step = 1 / config.VIDEO_FPS
shortest = config.MIN_EVENT_SECONDS  # 2초보다 짧은 구간은 버린다
# 잡음 문턱(이 값 이하인 밝기 차이는 버림)도 예시 영상에서 고른다
noise, by_noise = pick_noise({v: paths[v] for v in shown}, truth_shown,
                             shown_seconds, shortest)
costs = " · ".join(f"{n} {c:,}원" for n, c in
                   zip(by_noise["noise"], by_noise["cost"]))
print(f"잡음 문턱 {noise}(예시 영상 1시간당 비용 {costs})")
# 움직임 양: 프레임마다 바로 앞 프레임과의 밝기 차이(10fps 그대로)
start = time.perf_counter()
motion = {v: motion_series(paths[v], noise) for v in config.VIDEOS}
motion_took = time.perf_counter() - start
# 임곗값도 예시 영상에서: 영상 1시간당 가정 비용이 가장 낮은 값
cut, _ = pick_cut({v: motion[v] for v in shown}, truth_shown, step,
                  shown_seconds, shortest=shortest)
motion_pred = events_table({v: motion[v] for v in tests}, cut, step,
                           shortest)
motion_found = score_events(motion_pred, truth, seconds)
print(f"임곗값 {cut:.3f}(예시 영상) → 채점 영상: "
      f"{found_text(motion_found, seconds)}")
keep_events("움직임", motion_pred)
# 1초에 한 장만 견주면: 짧은 사건(상자 떨어짐)은?
slow = {v: motion_series(paths[v], noise, every=1.0)
        for v in shown + tests}
cut_1, _ = pick_cut({v: slow[v] for v in shown}, truth_shown, 1.0,
                    shown_seconds, shortest=shortest)
slow_pred = events_table({v: slow[v] for v in tests}, cut_1, 1.0,
                         shortest)
slow_found = score_events(slow_pred, truth, seconds)
drops = truth.index[truth["kind"] == "물건 떨어짐"]
for name, f in (("10fps", motion_found), ("1fps", slow_found)):
    print(f"{name}: 떨어짐 {f['hit'][drops].sum()}/{len(drops)} · "
          f"{found_text(f, seconds)}")
motion_plot(motion["t4"], cut, spans_of(truth, "t4"), light_spans("t4"),
            "채점 영상 t4의 움직임 양과 임곗값")
