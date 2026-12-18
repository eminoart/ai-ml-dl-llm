# c17_try
# 검증 PC 몇 초: 저장한 점수·구간을 다시 채점만 한다(다시 묻지 않음)
# 앞 절 셀(c16)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("llm_check", "deep_check")):
    raise RuntimeError("고쳐 보기는 c16 셀까지 먼저 실행하세요")

# 고쳐 보기: 임베딩 점수를 '위험 장면 닮음 − 안전 장면 닮음'으로
TOL = config.MATCH_TOL  # 시작 허용(초). 5.0으로도 바꿔 보세요
scores["diff"] = scores["score"] - scores["safe"]
cut_d, _ = pick_cut(by_video(scores, shown, column="diff"),
                    truth_shown, 1.0, shown_seconds)
diff_pred = events_table(by_video(scores, tests, column="diff"),
                         cut_d, 1.0)
tries = {"최대 닮음(판정 셀)": embed_pred, "위험 − 안전": diff_pred}
moved = cost_range([motion_pred], truths, seconds, TOL)
motion_row = dict(base, low=moved["low"], high=moved["high"])
for name, pred in tries.items():
    f = cost_range([pred], truths, seconds, TOL)
    boot = bootstrap_events(f["main"], moved["main"], seconds)
    check = judge_video(dict(deep, low=f["low"], high=f["high"]),
                        motion_row, boot)
    print(f"{name}(±{TOL:.0f}초): {found_text(f['main'], seconds)} · "
          f"움직임 규칙 대비 '{check['result']}'")
print(f"움직임 규칙(±{TOL:.0f}초): "
      f"{found_text(moved['main'], seconds)}")
