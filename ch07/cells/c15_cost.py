from review_kit.config import (API_PRICE_DATE, RATE_DATE,
                               WON_PER_DOLLAR)
from review_kit.plm import load_run
from review_kit.review_llm import api_cost, won

# LLM 요금: 실측 토큰 × 유료 단가(달러). 3회 3,000번 답의 평균
calls = len(answers)
tokens_in = int(answers["input_tokens"].sum())
tokens_out = int(answers["output_tokens"].sum())
per_review = {price: api_cost(tokens_in, tokens_out, price) / calls
              for price in ("표준", "Batch")}
fee_1000 = per_review["표준"] * 1000  # 리뷰 1,000건당 달러
print(f"호출 {calls:,}번 · 입력 토큰 {tokens_in:,} · 출력 토큰 "
      f"{tokens_out:,}(사고 토큰 포함) · 단가 확인 {API_PRICE_DATE}")
print(f"리뷰 1,000건당 API 요금: 표준 ${fee_1000:.3f}(약 "
      f"{won(fee_1000):,}원) · Batch ${per_review['Batch'] * 1000:.3f}"
      f" · 환율 {WON_PER_DOLLAR:,}원/달러({RATE_DATE}, 한국은행)")
# 테스트 39,980건을 다 보내면(계산값), 하루 1,000건씩 한 달이면
n, month = len(test), 1000 * 30
print(f"테스트 {n:,}건을 다 보내면(계산값): 순차 호출 약 "
      f"{answers['seconds'].mean() * n / 3600:.1f}시간 · 표준 약 "
      f"${per_review['표준'] * n:.2f} / Batch 약 "
      f"${per_review['Batch'] * n:.2f}(결과는 24시간 안 목표, "
      "48시간 넘으면 만료)")
print(f"하루 리뷰 1,000건이면 한 달(30일) 표준 약 "
      f"${per_review['표준'] * month:.2f}"
      f"(약 {won(per_review['표준'] * month):,}원)")
# 미세 조정 모델: API 요금은 0원, 걸리는 시간만 있다
run = ft_runs[42]
print(f"미세 조정 small(seed 42): 학습 {seconds_text(run.seconds)} · "
      f"테스트 {n:,}건 예측 {seconds_text(run.predict_seconds)}"
      f"({run.settings['device']}) · API 요금 0원")
# 참고 줄: 더 큰 모델(KcELECTRA-base, seed 1개)은 책이 저장한 결과
base_run = load_run("base-42")
base_cut, _ = pick_cut(y_fv, base_run.valid["proba"])
base_pred = base_run.test["proba"].to_numpy() >= base_cut
print(f"(참고) KcELECTRA-base seed 42: 1,000건당 "
      f"{cost_1000(y_test, base_pred):,}원 · 숫자 "
      f"{base_run.settings['params']:,}개 · 학습 "
      f"{seconds_text(base_run.seconds)}"
      f"({base_run.settings['device']})")
# GPU 없이 큰 모델로 학습 세트 전체를 1에폭 돌리면(계산값)
rows_done = base_run.settings["rows"] * base_run.settings["epochs"]
full = base_run.seconds / rows_done * len(train) / 3600
print(f"KcELECTRA-base로 학습 세트 {len(train):,}건 1에폭이면 약 "
      f"{full:.1f}시간({base_run.settings['device']}, 계산값)")
