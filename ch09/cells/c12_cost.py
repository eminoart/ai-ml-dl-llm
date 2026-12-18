# c12_cost
from review_kit.config import (AUDIO_PRICE_DATE, CALL_MINUTES,
                               CALLS_PER_DAY, DOC_AUDIO_TOKENS,
                               RATE_DATE, WON_PER_DOLLAR)
from review_kit.review_llm import api_cost, won
from review_kit.speech import month_minutes, per_minute, stt_device

# 한 달 통화: 하루 1,000통 × 평균 3분 × 30일(책의 가정, 출처 없음)
minutes = month_minutes()
print(f"한 달 통화 {minutes:,}분(하루 {CALLS_PER_DAY:,}통 × "
      f"{CALL_MINUTES}분 × 30일, 가정)")
# 받아쓰기 모델: 음성 1분을 처리한 시간(괄호는 잰 장치). API 요금 0원
stt_time = {}
for name, run in stt_runs.items():
    minute = per_minute(run["seconds"], audio_seconds[run.index])
    stt_time[name] = f"{minute:.1f}초({stt_device(run)})"
    hours = minute * minutes / 3600
    print(f"{name}: 음성 1분에 {stt_time[name]} · 한 달 "
          f"분량이면 {hours:,.0f}시간 · API 요금 0원(서버 비용 별도)")
# 제미나이: 가운데 회차의 실측 토큰 × 유료 단가(달러)
mid = llm_stt[llm_stt["run"] == middle]
spoken = audio_seconds[mid["id"]].sum()
print(f"오디오 1초 = {mid['audio_tokens'].sum() / spoken:.1f}토큰(문서 "
      f"기준 {DOC_AUDIO_TOKENS}토큰) · 음성 1분 입력 "
      f"{60 * mid['input_tokens'].sum() / spoken:,.0f}토큰 · 출력 "
      f"{60 * mid['output_tokens'].sum() / spoken:,.0f}토큰")
fee_minute = api_cost(mid["input_tokens"].sum(),
                      mid["output_tokens"].sum()) / (spoken / 60)
fee_month = fee_minute * minutes
print(f"제미나이: 음성 1분 ${fee_minute:.5f}(약 {won(fee_minute):,}원) "
      f"· 한 달 ${fee_month:,.2f}(약 {won(fee_month):,}원) · 단가 확인 "
      f"{AUDIO_PRICE_DATE} · 환율 {WON_PER_DOLLAR:,}원/달러({RATE_DATE})")
wait = mid["seconds"]
llm_minute = per_minute(wait, audio_seconds[mid["id"]])
print(f"제미나이: 한 번 묻는 데 가운데 {wait.median():.2f}초(호출 왕복, "
      f"95%가 {np.percentile(wait, 95):.2f}초 안) · 음성 1분에 "
      f"{llm_minute:.1f}초")
