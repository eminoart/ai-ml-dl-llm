# c06_bm25
# 키워드 검색: 형태소 낱말로 BM25 점수를 매긴다(6장 TF-IDF의 친척)
index = rt.bm25_index(passages, kiwi)
asked = rt.load_questions(split="예시")[2]  # 예시 질문 하나
print("질문:", asked["question"])
print("낱말:", rt.keyword_tokens(asked["question"], kiwi))
by_id = rt.passage_table(passages)
for rank, pid in enumerate(
        rt.bm25_search(index, passages, asked["question"], kiwi), 1):
    print(f"{rank}. {pid} {by_id[pid]['text'][:30]}…")
print("정답 근거:", asked["strict"])
# 질문 100개 모두 찾고 책이 저장한 결과와 견준다
ids = [q["id"] for q in questions]
bm25 = {q["id"]: rt.bm25_search(index, passages, q["question"], kiwi)
        for q in questions}
same = rt.same_search(bm25, rt.read_search("bm25", ids=ids))
print(f"BM25: 책의 저장 결과와 같은 질문 {same}/{len(ids)}개")
