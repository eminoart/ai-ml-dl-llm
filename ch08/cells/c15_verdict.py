from review_kit import (boot_text, close_limit, is_close, is_win,
                        one_sample_step, record_verdict)
from review_kit.compare import rough_won


def outcome(check):
    """판정 결과를 문장 끝말로"""
    if is_win(check):
        return "흔들림 범위를 넘어 이겨 씁니다"
    if check["result"] == "흔들림 안":
        return "흔들림 범위 안이라 이겼다고 할 수 없습니다"
    return "기준선보다 비싸 쓰지 않습니다"


# 판정(결정 118): 무거운 방법이 4부 기준선(MFCC)을 범위를 넘어 이기는가
base_text = (f"기준선 {base['cost_1000']:,}원(화자 5조각 "
             f"{base['low']:,}~{base['high']:,}원)")
deep_line = (f"딥러닝(wav2vec2-base 임베딩)은 {outcome(deep_check)}. "
             f"1,000건당 가정 비용 {base_text} 대 "
             f"{deep['cost_1000']:,}원({deep['low']:,}~"
             f"{deep['high']:,}원).")
boot = llm_check["bootstrap"]  # c14에서 잰 짝지은 부트스트랩(결정 145)
llm_line = (f"LLM(제미나이 오디오 입력)은 {outcome(llm_check)}. 같은 "
            f"{len(test_ids):,}건 기준선 {base['cost_1000']:,}원 대 LLM "
            f"3회 {llm_row['low']:,}~{llm_row['high']:,}원, 같은 녹음 "
            f"다시 뽑기 {boot_text(boot)}.")
# 이긴 방법에만 API 요금까지 더한 1,000건당 총비용(결정 142)
if is_win(llm_check):
    fee = won(fee_1000)
    llm_line += (f" API 요금까지 더하면 1,000건당 "
                 f"{llm_row['cost_1000'] + fee:,}원(요금 {fee:,}원).")
if is_win(deep_check):
    deep_line += " API 요금은 0원."
verdict = (f"ARS '예/아니요' 알아듣기(지금 운영 '모두 넘김' "
           f"{rows[0]['cost_1000']:,}원): {deep_line} {llm_line}")
print(verdict)
# 딥러닝(테스트 전체): 아슬아슬할 때만 부트스트랩(결정 120·131)
step = one_sample_step(y_test, worst=config.WRONG_COST)
limit = close_limit(base["high"] - base["low"], step=step)
print(f"딥러닝: 아슬아슬 문턱 {limit:,.0f}원(n={len(y_test):,})")
if is_close(deep_check, base, step=step):
    deep_check["bootstrap"] = deep_boot = bootstrap_diff(*(
        ars_costs(y_test, p["done"]) for p in (w2v_pick, mfcc_pick)))
    print(f"  딥러닝 − 기준선(다시 뽑기 {deep_boot['n']:,}번, "
          f"seed {deep_boot['seed']}): {boot_text(deep_boot)}")
else:
    print("  아슬아슬하지 않아 부트스트랩 생략")
# LLM: 문턱과 상관없이 늘 짝지은 부트스트랩(결정 145)
print(f"LLM: {llm['middle']}회차 − 기준선(다시 뽑기 {boot['n']:,}번, "
      f"seed {boot['seed']}): {boot_text(boot)} → "
      f"{llm_check['result']}")
# 면접 답변 한 줄(E21 문장으로 시작, 둥근 숫자 두 개까지)
saved_won = rough_won(rows[0]["cost_1000"] - base["cost_1000"])
deep_won = rough_won(base["cost_1000"] - deep["cost_1000"])
deep_said = (f"그보다 약 {deep_won} 더 싸서 썼고" if is_win(deep_check)
             else "그보다 낫다고 할 수 없어 쓰지 않았고")
llm_said = ("이겼지만 한 건 응답이 1초 넘게 걸렸습니다"
            if is_win(llm_check) else "이겼다고 할 수 없었습니다")
interview = ("모르면 넘기는 기준을 먼저 정해야 어느 모델이 나은지 잴 수 "
             "있습니다. 1초 '예/아니요'에서 MFCC 요약과 단순한 분류기만으로"
             f" 전부 상담원에게 넘길 때보다 1,000건당 약 {saved_won} "
             f"아꼈고, 사전학습 음성 모델은 {deep_said}, LLM은 "
             f"{llm_said}.")
print("면접 답변:", interview)
record_verdict(
    4, 8, front, verdict, interview,
    models={"전통 ML": base["name"],
            "딥러닝": "@".join(config.AUDIO_MODEL),
            "LLM": f"{GEMINI_MODEL} zero-shot(오디오 입력)"},
    task="ARS에서 고객의 짧은 대답(yes·no) 알아듣기, 모르면 넘김",
    data=f"Speech Commands v0.02(CC BY 4.0), 공식 목록(화자 단위), "
         f"테스트 {len(y_test):,}건(ARS 비율 층화)",
    checks=[deep_check, llm_check], stage="앞쪽",
    assumptions={
        "갈래": "yes · no · 모르는 말(33단어) · 무음(책이 자른 잡음 1초)",
        "ARS 비율": "yes 40 · no 40 · 모르는 말 15 · 무음 5(%)",
        "맞힘": config.RIGHT_COST, "넘김": config.HANDOVER_COST,
        "잘못 알아들음": config.WRONG_COST,
        "거절 임곗값": f"검증 세트 비용 최소: MFCC {mfcc_pick['cut']:.2f}"
                  f" · wav2vec2 {w2v_pick['cut']:.2f} · LLM "
                  f"{llm['cut']:.2f}",
        "LLM 표본": f"검증 {len(llm_valid):,}건 × 1회 · 테스트 "
                  f"{len(test_ids):,}건 × {config.AUDIO_LLM_RUNS}회",
        "단가": f"표준 입력 $0.30(오디오 같음)·출력 $2.50(100만 토큰당), "
              f"확인 {AUDIO_PRICE_DATE}",
        "환율": f"{WON_PER_DOLLAR:,}원/달러(한국은행 매매기준율 "
              f"{RATE_DATE})",
        "아슬아슬 문턱": "max(폭의 10%, 한 건 값의 2배)",
        "표본 평가": "같은 표본 짝지은 부트스트랩 5,000번, seed 42, "
                 "95% 구간이 0을 품으면 흔들림 안(결정 145)"},
    packages=("scikit-learn", "torch", "transformers", "librosa",
              "google-genai"))
print("1~5줄째: 3~7장 판정(저장소 기본값)")
