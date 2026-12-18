from review_kit import cost_1000
from review_kit.compare import read_verdicts, stage_rows
from review_kit.config import LLM_RUNS, LLM_TEST_ROWS, LLM_VALID_ROWS
from review_kit.report import show
from review_kit.review_llm import (few_examples, llm_reviews,
                                   pick_kind, run_scores)
from review_kit.sample import sample_reviews

# 3부 기준선: 6장 판정 기록(4줄째)의 형태소 단위 줄
record6 = read_verdicts().query("chapter == 6").iloc[0]
rows6 = stage_rows(record6)
base6 = next(r for r in rows6 if r["name"].startswith("형태소"))
print(f"3부 기준선 {base6['name']}: 테스트 1,000건당 "
      f"{base6['cost_1000']:,}원(흔들림 {base6['low']:,}~"
      f"{base6['high']:,}원, 6장)")
# LLM에 물을 표본(층화, seed 42): 검증 200건, 테스트 1,000건
valid_200 = sample_reviews(valid, LLM_VALID_ROWS).set_index("row")
test_1000 = sample_reviews(test, LLM_TEST_ROWS).set_index("row")
examples = few_examples(train)  # few-shot 예시 8건(학습 세트)
# 검증 표본으로 zero-shot·few-shot 중 가정 비용이 낮은 쪽을 고른다
valid_costs = {}
for kind, shots in (("zero", None), ("few", examples)):
    got = llm_reviews(valid_200["text"], shots, cache="ch07-valid")
    valid_costs[kind] = cost_1000(valid_200["label"], got["pred"])
kind = pick_kind(valid_costs)
shots = examples if kind == "few" else None
print(f"검증 {len(valid_200)}건 1,000건당: zero-shot "
      f"{valid_costs['zero']:,}원 · "
      f"few-shot {valid_costs['few']:,}원 → {kind}-shot")
# 고른 방식으로 테스트 1,000건을 세 번 물은 저장 응답으로 채점
answers = llm_reviews(test_1000["text"], shots, cache="ch07-test",
                      runs=LLM_RUNS)
llm_runs = run_scores(answers, y_by_row, cost_1000)
show(llm_runs, formatters={"가정 비용": "{:,}".format,
                           "재현율": "{:.3f}".format,
                           "정밀도": "{:.3f}".format})
# 같은 1,000건을 6장 형태소 모델(저장 예측)로 다시 채점한다
same6 = preds6.set_index("row").loc[test_1000.index]
y_1000 = same6["label"].to_numpy()
base_1000 = cost_1000(y_1000, same6["morph"])
low, high = llm_runs["가정 비용"].min(), llm_runs["가정 비용"].max()
print(f"같은 {len(test_1000):,}건, 1,000건당 가정 비용: 6장 형태소 모델 "
      f"{base_1000:,}원 · LLM 3회 {low:,}~{high:,}원")
