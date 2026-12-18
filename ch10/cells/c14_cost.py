# c14_cost
from review_kit.config import (DOC_VIDEO_TOKENS, RATE_DATE,
                               VIDEO_PRICE_DATE, WON_PER_DOLLAR)
from review_kit.review_llm import api_cost, won
from review_kit.video import month_minutes, per_minute

# 한 달 영상: 카메라 10대 × 하루 10시간 × 30일(책의 가정, 출처 없음)
minutes = month_minutes()
print(f"한 달 영상 {minutes:,}분(카메라 {config.CAMERAS}대 × 하루 "
      f"{config.CAMERA_HOURS}시간 × {config.MONTH_DAYS}일, 가정)")
# 움직임·임베딩: 영상 1분을 처리한 시간. API 요금은 0원
all_minutes = sum(s["seconds"] for s in config.VIDEOS.values()) / 60
cpu_minute = {"움직임 규칙": motion_took / all_minutes,
              "임베딩 찾기": scores["took"].sum() / all_minutes}
for name, sec in cpu_minute.items():
    print(f"{name}: 영상 1분에 {sec:.1f}초(CPU) · 한 달 분량이면 "
          f"{sec * minutes / 3600:,.0f}시간 · API 요금 0원(서버 비용 "
          "별도)")
# 제미나이: 가운데 회차의 실측 토큰 × 유료 단가(달러)
mid = answers[answers["run"] == llm_middle]
print(f"영상 1초 = {mid['video_tokens'].sum() / seconds:.0f}토큰(문서: "
      f"기본 해상도 약 {DOC_VIDEO_TOKENS}토큰, 소리 포함) · 영상 1분 입력 "
      f"{60 * mid['input_tokens'].sum() / seconds:,.0f}토큰 · 출력 "
      f"{60 * mid['output_tokens'].sum() / seconds:,.0f}토큰")


def fee_per_minute(part, video_seconds):
    """실측 토큰 × 단가 → 영상 1분당 달러"""
    dollars = api_cost(part["input_tokens"].sum(),
                       part["output_tokens"].sum())
    return dollars / (video_seconds / 60)


fee_minute = fee_per_minute(mid, seconds)
fee_month = fee_minute * minutes
print(f"제미나이: 영상 1분 ${fee_minute:.5f}(약 {won(fee_minute):,}원) "
      f"· 한 달 ${fee_month:,.2f}(약 {won(fee_month):,}원) · 단가 확인 "
      f"{VIDEO_PRICE_DATE} · 환율 {WON_PER_DOLLAR:,}원/달러({RATE_DATE})")
llm_minute = per_minute(mid["seconds"], seconds)
print(f"제미나이: 한 편(50초) 묻는 데 가운데 {mid['seconds'].median():.1f}"
      f"초 · 영상 1분에 {llm_minute:.1f}초")
high = by_fps[config.VIDEO_FPS_HIGH]
high_fee = fee_per_minute(high, short_seconds * 3)
print(f"fps {config.VIDEO_FPS_HIGH}: 영상 1분 ${high_fee:.5f}(약 "
      f"{won(high_fee):,}원) · 한 달 약 {won(high_fee * minutes):,}원")
