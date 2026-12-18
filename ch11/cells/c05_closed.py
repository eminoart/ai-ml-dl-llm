# c05_closed
# 0번째 줄: 문단 없이 같은 프롬프트로 묻는다(저장 응답, 3회)
closed = rt.method_answers("closed", tests, passages)
print(rt.answer_prompt(tests[0], [])[:160], "…")
for run in rt.run_scores(closed).to_dict("records"):
    print(f"검색 없이 {run['run']}회: 맞음 {run['정답률']:.1%} · 모름 "
          f"{run['모름']} · 오답 {run['오답']} · 1,000문항당 "
          f"{run['cost']:,}원")
