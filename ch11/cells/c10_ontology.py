# c10_ontology
# 작은 온톨로지: 개체 종류 5개와 관계 8개(예시 질문·문서만 보고 정함)
print("개체 종류:", ", ".join(rt.ENTITY_KINDS))
show(pd.DataFrame(rt.RELATIONS.items(), columns=["관계", "뜻"]))
# 제미나이가 문단마다 트리플을 뽑았다(JSON 스키마 enum, 저장 응답 3회)
triples = rt.read_triples(passages)
first = triples[0]
print("spec-vc510#1에서 뽑은 트리플(1회차):")
show(first[first["passage"] == "spec-vc510#1"].drop(columns="passage"))
print("회차별 트리플 수:", " · ".join(f"{i}회 {len(t)}개"
                                for i, t in enumerate(triples, 1)))
# 틀린 장면 후보: enum으로 묶지 않으면 관계 이름이 흩어지나
part = [p for p in passages if p["id"] in rt.FREE_IDS]
free = rt.read_triples(part, kind="free", runs=1)[0]
names = free["관계"].value_counts()
outside = [n for n in names.index if n not in rt.RELATIONS]
print(f"enum 없이 뽑은 {len(part)}문단: 관계 이름 {len(names)}가지"
      f"(목록 밖 {len(outside)}가지)")
