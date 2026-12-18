# c10_leak
# 틀린 장면: 예시 장면을 채점 영상 안에서 고르면(같은 영상의 정답 구간)
leak = by_video(scores, tests, column="leak")
cut_l, _ = pick_cut(leak, truth, 1.0, seconds)  # 임곗값도 채점 영상에서
leak_found = score_events(events_table(leak, cut_l, 1.0), truth,
                          seconds)
for name, f in (("예시를 예시 영상에서", embed_found),
                ("예시를 채점 영상에서(누수)", leak_found)):
    print(f"{name}: {found_text(f, seconds)}")
