# c08_vector
# 검증 PC 약 30~45초(모델 약 470MB 받기 포함)
# 벡터 검색: 질문과 문단을 같은 공간의 벡터로(4장 임베딩)
# HF_TOKEN 경고가 나와도 그대로 두세요(토큰 없이 받아짐, 7장과 같음)
e5 = rt.load_e5()
texts = [rt.passage_input(p) for p in passages]
passage_vecs = rt.embed_texts(e5, texts, prefix="passage: ")
question_vecs = rt.embed_texts(e5, [q["question"] for q in questions],
                               prefix="query: ")
print("벡터 모양:", passage_vecs.shape)
vector = {q["id"]: rt.vector_search(v, passage_vecs, passages)
          for q, v in zip(questions, question_vecs)}
same = rt.same_search(vector, rt.read_search("vector", ids=ids))
print(f"벡터: 책의 저장 결과와 같은 질문 {same}/{len(ids)}개")
# 틀린 장면: 접두어(query:/passage:)를 빼면
plain_p = rt.embed_texts(e5, texts, prefix="")
plain_q = rt.embed_texts(e5, [q["question"] for q in questions],
                         prefix="")
plain = {q["id"]: rt.vector_search(v, plain_p, passages)
         for q, v in zip(questions, plain_q)}
print(f"재현율@5(엄격) 접두어 있음 {rt.mean_recall(tests, vector):.3f}"
      f" · 접두어 없음 {rt.mean_recall(tests, plain):.3f}")
