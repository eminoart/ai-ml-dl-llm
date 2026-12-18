import numpy as np
from review_kit.config import (API_PRICES, AUDIO_PRICE_DATE, ARS_DAILY,
                               DOC_AUDIO_TOKENS, RATE_DATE,
                               WON_PER_DOLLAR)
from review_kit.review_llm import api_cost, won

# LLM 한 건: 실측 토큰(3회 3,000번 답의 평균) × 유료 단가(달러)
calls = len(llm_test)
heard = llm_test["audio_tokens"].median()
asked = llm_test["input_tokens"].mean()
print(f"1초 녹음 1건 입력: 오디오 {heard:.0f}토큰(문서 기준 1초 "
      f"{DOC_AUDIO_TOKENS}토큰) + 글 {asked - heard:.0f}토큰 · 출력 "
      f"{llm_test['output_tokens'].mean():.0f}토큰(사고 토큰 포함)")
fee = api_cost(llm_test["input_tokens"].sum(),
               llm_test["output_tokens"].sum()) / calls
fee_1000 = fee * 1000
print(f"1,000건당 API 요금: 표준 ${fee_1000:.3f}(약 {won(fee_1000):,}"
      f"원) · 단가 확인 {AUDIO_PRICE_DATE}(오디오 입력 = 글 입력 "
      f"${API_PRICES['표준']['input']:.2f}/100만 토큰)")
month = fee * ARS_DAILY * 30
print(f"하루 ARS 대답 {ARS_DAILY:,}건(가정)이면 한 달 약 ${month:.2f}"
      f"(약 {won(month):,}원, 환율 {WON_PER_DOLLAR:,}원/달러 "
      f"{RATE_DATE})")
# ARS는 대답 직후 반응해야 한다: 1건 응답까지 걸린 시간
wait = llm_test["seconds"]
print(f"1건 응답(가운데 값): MFCC {mfcc_run.one_seconds:.3f}초 · "
      f"wav2vec2 {w2v_run.one_seconds:.3f}초(CPU) · LLM "
      f"{wait.median():.2f}초(호출 왕복, 95%가 "
      f"{np.percentile(wait, 95):.2f}초 안)")
