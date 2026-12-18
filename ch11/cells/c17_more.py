# c17_more
# 검증 PC 몇 초: 저장 응답·저장 결과만 다시 채점한다(다시 묻지 않음)
# 앞 절 셀(c16)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if "tables" not in globals():
    raise RuntimeError("이 셀은 c16 셀까지 먼저 실행하세요")

# 틀린 장면: 채점 질문의 틀린 답을 보고 프롬프트를 고치면(누수 판)
leak = rt.method_answers("bm25", tests, passages, saved["bm25"],
                         kind="leak", runs=1, head=rt.LEAK_HEAD)
pairs = (("예시로 정한 프롬프트(1회)", tables["bm25"]),
         ("채점 질문으로 고친 프롬프트", leak))
for name, answer_table in pairs:
    run = rt.run_scores(answer_table).to_dict("records")[0]
    print(f"BM25 {name}: 맞음 {run['정답률']:.1%} · 모름 {run['모름']} "
          f"· 오답 {run['오답']} · 1,000문항당 {run['cost']:,}원")
# 참고: BM25와 그래프를 번갈아 섞으면(호출 없음, 재현율만)
mixed = {q["id"]: rt.hybrid(saved["bm25"][q["id"]],
                            saved["graph"][q["id"]]) for q in tests}
print(f"재현율@5(엄격): BM25 {rt.mean_recall(tests, saved['bm25']):.3f}"
      f" · BM25+그래프 {rt.mean_recall(tests, mixed):.3f} · 다중 홉 "
      f"완전 재현 {rt.full_recall(tests, mixed):.0%}")
