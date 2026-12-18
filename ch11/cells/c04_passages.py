# c04_passages
# 문서를 문단으로 나눈다(제목 줄·빈 줄 기준, 겹침 없음)
passages = rt.split_passages(docs)
sizes = [len(p["text"]) for p in passages]
print(f"문단 {len(passages)}개 · 길이 {min(sizes)}~{max(sizes)}자 · "
      f"합 {sum(sizes):,}자")
one = rt.passage_table(passages)["spec-vc510#1"]
print(f"문단 ID {one['id']} · 절 '{one['section']}'")
# 모든 방법이 이 글(문서 제목 + 문단)을 똑같이 쓴다
print(rt.passage_input(one))
