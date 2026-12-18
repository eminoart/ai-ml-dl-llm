# c13_wikilink
# 사람이 단 [[위키링크]]로 만든 문서 그래프(옵시디언 그래프 뷰와 같음)
links = rt.wikilink_graph(docs)
print(f"위키링크 그래프: 문서 {links.number_of_nodes()}개 · 링크 "
      f"{links.number_of_edges()}개(관계 이름 없음)")
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
rt.draw_graph(links, left, "사람이 단 위키링크: 노드 = 문서", {})
rt.draw_graph(graphs[graph_run - 1], right,
              "제미나이가 뽑은 그래프: 노드 = 개체", {}, color="#f5a35a")
plt.show()
# BM25 1등 문서와 위키링크로 이어진 문서 안에서만 BM25 순서로 5개
wiki = {}
for q in questions:
    ranking = rt.bm25_search(index, passages, q["question"], kiwi,
                             k=len(passages))
    wiki[q["id"]] = rt.wikilink_search(links, ranking, passages)
print(f"재현율@5(엄격): 위키링크 {rt.mean_recall(tests, wiki):.3f} · "
      f"BM25 {rt.mean_recall(tests, bm25):.3f} · 그래프 "
      f"{rt.mean_recall(tests, graph):.3f}")
