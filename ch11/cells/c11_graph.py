# c11_graph
import matplotlib.pyplot as plt

# 회차마다 트리플로 그래프를 만든다(이름이 같으면 한 개체)
graphs = [rt.build_graph(t.to_dict("records")) for t in triples]
for i, g in enumerate(graphs, 1):
    size = rt.graph_summary(g)
    print(f"{i}회 그래프: 개체 {size['nodes']}개 · 관계 {size['edges']}개")
relations = rt.graph_summary(graphs[0])["relations"]
show(pd.Series(relations).rename("간선 수").rename_axis("관계")
     .reset_index())
# 채점 질문의 정답 근거 문단 가운데 트리플이 하나라도 나온 문단
need = {pid for q in tests for group in q["strict"] for pid in group}
print(f"정답 근거 문단 {len(need)}개 중 트리플이 있는 문단 "
      f"{len(need & set(first['passage']))}개(1회차)")
# 틀린 장면: 이름이 같은 두 사람이 한 개체로 합쳐진다
person = "김지훈"
near = rt.around(graphs[0], person)
print(f"'{person}'과 이어진 개체:", ", ".join(sorted(
    graphs[0].nodes[n]["name"] for n in near if n != person)))
fig, ax = plt.subplots(figsize=(6, 4))
rt.draw_graph(near, ax, f"1회 그래프에서 '{person}' 한 노드의 이웃")
plt.show()
