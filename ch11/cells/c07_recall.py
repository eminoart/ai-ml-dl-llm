# c07_recall
# 근거 재현율@5를 손으로: 근거 묶음 2개 중 하나만 5개 안에 있다
groups = [["spec-vc510#1"], ["org-rnd#4"]]
found = ["spec-vc510#4", "spec-vc510#1", "org-rnd#3", "proj-robo2#1",
         "spec-vc510#3", "org-rnd#4"]  # 6등은 세지 않는다
print("재현율@5:", rt.recall_at_k(groups, found),
      "· 모두 찾았나:", rt.all_found(groups, found))
# 채점 질문 80개(답 없음 12개는 빼고 68개)의 평균
for rule, name in (("strict", "엄격"), ("loose", "느슨")):
    print(f"BM25 재현율@5({name}): "
          f"{rt.mean_recall(tests, bm25, rule):.3f}")
print(f"다중 홉 완전 재현: {rt.full_recall(tests, bm25):.1%}")
