# c18_try
# 고쳐 보기: 단가와 질문 유형 비율을 바꿔 판정이 바뀌는지(호출 없음)
if "tables" not in globals():
    raise RuntimeError("고쳐 보기는 c16 셀까지 먼저 실행하세요")

PRICES = {"find": 30_000, "bad": 10_000, "check": 1_000}  # 바꿔 보세요
SHARES = {"단일 홉": 0.7, "다중 홉": 0.1, "비교": 0.1, "전체": 0.05,
          "답 없음": 0.05}  # 질문 유형 비율(합 1). 바꿔 보세요
names = {"bm25": "BM25", "vector": "벡터", "graph": "그래프"}
for label, prices in (("책의 단가", rt.default_prices()),
                      ("바꾼 단가", PRICES)):
    new = {m: rt.question_costs(tables[m], rows[m]["run"], prices)
           for m in names}
    words = []
    for m in ("vector", "graph"):
        boot = rt.bootstrap_paired(new[m], new["bm25"], strata)
        words.append(f"{names[m]}−BM25 {boot_text(boot)}")
    print(f"{label} {prices}: " + " · ".join(words))
    print("  유형 비율을 바꾸면 1,000문항당: " + " · ".join(
        f"{names[m]} {rt.reweighted(c, strata, SHARES):,}원"
        for m, c in new.items()))
