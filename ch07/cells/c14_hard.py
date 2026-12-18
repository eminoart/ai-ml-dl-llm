from review_kit.sample import HARD_WORDS, hard_reviews

# 어려운 리뷰: 규칙으로 먼저 고정(세 방법 결과를 보기 전)
# ① 역접·조건·비교 표현 ② 6장 형태소 모델 불만 확률 0.3~0.7
print("규칙 ① 표현:", " · ".join(HARD_WORDS))
hard = hard_reviews(test, preds6["morph_proba"]).set_index("row")
y_hard = hard["label"].to_numpy()
# 테스트 세트 안에서 어려운 리뷰의 위치(저장 예측·미세 조정 예측용)
spot = pd.Series(range(len(test)), test["row"]).loc[hard.index]
spot = spot.to_numpy()
hard_answers = llm_reviews(hard["text"], shots, cache="ch07-test",
                           runs=LLM_RUNS)
hard_llm = run_scores(hard_answers, y_by_row, cost_1000)["가정 비용"]
hard_ft = [cost_1000(y_hard, ft_preds[s][spot])
           for s in config.FT_SEEDS]
hard_rows = pd.DataFrame([
    {"방법": "6장 형태소 단위", "1,000건당(원)":
        f"{cost_1000(y_hard, preds6['morph'].to_numpy()[spot]):,}"},
    {"방법": "미세 조정 small(seed 3개)",
     "1,000건당(원)": f"{min(hard_ft):,}~{max(hard_ft):,}"},
    {"방법": f"LLM({kind}-shot, 3회)",
     "1,000건당(원)": f"{hard_llm.min():,}~{hard_llm.max():,}"}])
show(hard_rows)
print(f"참고 표(n={len(hard)}): 6장 모델이 헷갈린 리뷰를 골라 6장 "
      "모델에 불리하게 기운다. 판정은 전체(같은 표본)로만")
