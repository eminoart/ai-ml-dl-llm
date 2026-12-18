# c11_gemini
from review_kit.video import false_alarms

# 제미나이: 채점 영상을 한 편씩 통째로(1초에 한 장, 기본값) 3회
for run, preds in zip(runs, llm_runs):
    f = score_events(preds, truth, seconds)
    print(f"{run}회: {found_text(f, seconds)} · 시작 차이 가운데 "
          f"{np.median(f['shifts']):+.1f}초")
llm_middle = cost_range(llm_runs, truths, seconds)["run"]
print(f"가운데 회차: {llm_middle}회(1시간당 비용 기준)")
# 틀린 장면: 정답에 없는 장면을 그럴듯한 이유와 함께 적은 것
wrong = false_alarms(llm_runs[llm_middle - 1], truth)
show(wrong[["video", "start", "end", "kind", "reason"]])
