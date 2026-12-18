# c12_graph_search
# 질문 속 개체(이름을 글자로 비교, LLM 없음)에서 2홉까지의 문단
asked = shown[6]
print("질문:", asked["question"])
seeds = rt.link_entities(asked["question"], graphs[0])
print("찾은 개체:", seeds)
print("넣을 문단:", rt.graph_search(graphs[0], seeds, passages))
graph_runs = [{q["id"]: rt.graph_search(
    g, rt.link_entities(q["question"], g), passages)
    for q in questions} for g in graphs]
for i, found in enumerate(graph_runs, 1):
    same = rt.same_search(found, rt.read_search("graph", i, ids))
    print(f"그래프 {i}회: 재현율@5 엄격 "
          f"{rt.mean_recall(tests, found):.3f} · 느슨 "
          f"{rt.mean_recall(tests, found, 'loose'):.3f} · 책의 저장 "
          f"결과와 같은 질문 {same}/{len(ids)}개")
# 답은 재현율이 가운데인 그래프 하나로만 만든다(E22)
graph_run = rt.middle_index([rt.mean_recall(tests, f)
                             for f in graph_runs])
graph = graph_runs[graph_run - 1]
empty = sum(not graph[q["id"]] for q in tests)
print(f"대표 그래프 {graph_run}회 · 개체를 못 찾아 문단이 없는 질문 "
      f"{empty}/{len(tests)}개")
print("그래프 유형별 재현율@5 엄격:", " · ".join(
    f"{k} {v:.3f}" for k, v in rt.recall_by_type(tests, graph).items()))
rt.recall_bars({"BM25": rt.recall_by_type(tests, bm25),
                "벡터": rt.recall_by_type(tests, vector),
                "그래프": rt.recall_by_type(tests, graph)},
               "질문 유형별 재현율@5(채점 질문, 엄격)")
