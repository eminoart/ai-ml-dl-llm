# c09_by_type
# 질문 유형·함정별로 나눠 보기(유형마다 문항이 적어 판정하지 않음)
rows = []
for name, found in (("BM25", bm25), ("벡터", vector)):
    rows.append({"방법": name, **rt.recall_by_type(tests, found)})
for trap in ("BM25", "벡터"):
    part = [q for q in tests if q["trap"] == trap]
    for row, found in zip(rows, (bm25, vector)):
        row[f"{trap} 함정({len(part)})"] = rt.mean_recall(part, found)
show(pd.DataFrame(rows).round(3))
