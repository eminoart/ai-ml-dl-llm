# c14_answers
# 찾은 문단 5개를 같은 프롬프트에 넣어 답하게 했다(저장 응답 3회)
found_by = {"bm25": bm25, "vector": vector, "graph": graph}
answers = {m: rt.method_answers(m, tests, passages, found)
           for m, found in found_by.items()}
for method, table in answers.items():
    for run in rt.run_scores(table).to_dict("records"):
        print(f"{method} {run['run']}회: 맞음 {run['정답률']:.1%} · 모름 "
              f"{run['모름']} · 오답 {run['오답']} · 1,000문항당 "
              f"{run['cost']:,}원")
# 다중 홉 질문 하나를 세 방법이 어떻게 답했나(1회차)
one = next(q for q in tests if q["id"] == "q034")
print("질문:", one["question"], "· 정답:", one["answers"][0])
for method, table in answers.items():
    row = table.query("id == 'q034' and run == 1").iloc[0]
    print(f"  {method}: {row['answer']}({rt.answer_label(row)})")
# 키가 있으면 같은 질문을 BM25 문단으로 한 번 실제로 묻는다(저장 안 함)
prompt = rt.answer_prompt(one, rt.contexts("bm25", [one], passages,
                                           bm25)["q034"])
live = rt.live_answer(prompt)
if live is not None:
    print("실제 호출 답:", live.strip())
