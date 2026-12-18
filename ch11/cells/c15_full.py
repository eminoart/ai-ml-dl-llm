# c15_full
# 기준 줄: 검색 없이 문단 201개를 전부 넣는다(저장 응답 3회, 판정 밖)
full = rt.method_answers("full", tests, passages)
full_runs = rt.run_scores(full)
for run in full_runs.to_dict("records"):
    print(f"전부 넣기 {run['run']}회: 맞음 {run['정답률']:.1%} · 모름 "
          f"{run['모름']} · 오답 {run['오답']} · 1,000문항당 "
          f"{run['cost']:,}원")
tokens = full_runs["tokens"].mean()
print(f"질문 하나에 넣은 토큰 {tokens:,.0f}개 · API 약 "
      f"{full_runs['api_won'].mean():.1f}원(BM25는 "
      f"{rt.run_scores(answers['bm25'])['tokens'].mean():,.0f}개)")
# 문서가 늘면 넣을 토큰도 문서 수만큼 는다(문서 하나 평균으로 어림)
per_doc = tokens / len(docs)
for n in (40, 400, 4_000):
    won = per_doc * n * config.PRICE_INPUT / 1e6 * config.WON_PER_DOLLAR
    over = " (입력 한도 1,048,576토큰 초과: 한 번에 못 넣음)" \
        if per_doc * n > 1_048_576 else ""
    print(f"문서 {n:,}개: 질문 하나에 약 {per_doc * n:,.0f}토큰 · "
          f"1,000문항이면 입력 요금 약 {won * 1000:,.0f}원{over}")
