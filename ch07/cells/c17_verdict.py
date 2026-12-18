from review_kit import (boot_text, bootstrap_diff, close_limit,
                        is_close, is_win, one_sample_step,
                        record_verdict)
from review_kit.compare import rough_won
from review_kit.score import row_costs


def outcome(check):
    """판정 결과를 문장 끝말로"""
    if is_win(check):
        return "흔들림 범위를 넘어 이겨 씁니다"
    if check["result"] == "흔들림 안":
        return "흔들림 범위 안이라 이겼다고 할 수 없습니다"
    return "기준선보다 비싸 쓰지 않습니다"


# 판정(결정 118): 무거운 방법이 3부 기준선을 범위를 넘어 이기는가
base_text = f"기준선 {base6['cost_1000']:,}원"
ft_line = (f"미세 조정(KoELECTRA-small)은 {outcome(ft_check)}. 1,000건당"
           f" 가정 비용 {base_text}(흔들림 {base6['low']:,}~"
           f"{base6['high']:,}원) 대 {ft_row['cost_1000']:,}원(seed "
           f"3개 {ft_row['low']:,}~{ft_row['high']:,}원).")
boot = llm_check["bootstrap"]  # c16에서 잰 짝지은 부트스트랩(결정 145)
llm_line = (f"LLM({kind}-shot)은 {outcome(llm_check)}. 같은 {n_llm} "
            f"기준선 {base_1000:,}원 대 LLM 3회 {llm_row['low']:,}~"
            f"{llm_row['high']:,}원, 같은 리뷰 다시 뽑기 "
            f"{boot_text(boot)}.")
# 이긴 방법에만 API 요금까지 더한 1,000건당 총비용(결정 142)
fees = {"미세 조정": 0, "LLM": won(fee_1000)}
for check, row in ((ft_check, ft_row), (llm_check, llm_row)):
    if is_win(check):
        fee = fees[row["short"]]
        total = row["cost_1000"] + fee
        line = f" API 요금까지 더하면 1,000건당 {total:,}원"
        line += (f"(요금 {fee:,}원, 환율 {WON_PER_DOLLAR:,}원/달러 "
                 f"{RATE_DATE})." if fee else "(요금 0원).")
        if row["short"] == "LLM":
            llm_line += line
        else:
            ft_line += line
verdict = f"불만 리뷰 고르기: {ft_line} {llm_line}"
print(verdict)
# 미세 조정(테스트 전체): 아슬아슬할 때만 부트스트랩(결정 120·131)
worst = max(REVIEW_COST, MISSED_COMPLAINT)
step = one_sample_step(y_test, worst=worst)
limit = close_limit(base6["high"] - base6["low"], step=step)
print(f"미세 조정: 아슬아슬 문턱 {limit:,.0f}원(n={len(y_test):,})")
if is_close(ft_check, base6, step=step):
    costs = [row_costs(y_test, p, REVIEW_COST, MISSED_COMPLAINT)
             for p in (ft_preds[mid], preds6["morph"].to_numpy())]
    ft_check["bootstrap"] = ft_boot = bootstrap_diff(*costs)
    print(f"  미세 조정 − 기준선(다시 뽑기 {ft_boot['n']:,}번, seed "
          f"{ft_boot['seed']}): {boot_text(ft_boot)}")
else:
    print("  아슬아슬하지 않아 부트스트랩 생략")
# LLM(표본 1,000건): 문턱과 상관없이 늘 짝지은 부트스트랩(결정 145)
print(f"LLM: 표본 {n_llm}으로만 재서 같은 리뷰를 다시 뽑아 봄")
mid_no = int(middle["회차"])
print(f"  LLM {mid_no}회차 − 기준선(다시 뽑기 {boot['n']:,}번, seed "
      f"{boot['seed']}): {boot_text(boot)} → {llm_check['result']}")
# 면접 답변 한 줄(둥근 숫자 두 개까지, 5천 원 단위로 어림)
gap = rough_won(base6["cost_1000"] - ft_row["cost_1000"])
ft_said = (f"단어 빈도 모델보다 1,000건당 약 {gap} 싸서 썼고"
           if is_win(ft_check) else "단어 빈도 모델을 넘지 못해 안 썼고")
if is_win(llm_check):
    llm_said = (f"이겼지만 1,000건당 요금 약 {round(fees['LLM'], -1):,}"
                "원이 더 붙었습니다")
elif llm_check["result"] == "흔들림 안":
    llm_said = "비슷해 이겼다고 할 수 없었습니다"
else:
    llm_said = "기준선보다 비싸 쓰지 않았습니다"
interview = ("더 큰 모델은 같은 시험지에서 이긴 만큼만, 한 건 값까지 "
             "따져서 씁니다. 리뷰 4만 건 시험지에서 미세 조정한 작은 "
             f"모델은 {ft_said}, LLM은 같은 표본에서 {llm_said}.")
print("면접 답변:", interview)
record_verdict(
    3, 7, final, verdict, interview,
    models={"전통 ML": base6["name"],
            "딥러닝": f"{config.SMALL_MODEL[0]}@{config.SMALL_MODEL[1]}",
            "LLM": f"{GEMINI_MODEL} {kind}-shot"},
    task="상품 리뷰에서 불만 리뷰 고르기",
    data=f"bab2min 네이버 쇼핑 리뷰, 6장과 같은 나누기, 테스트 "
         f"{len(test):,}건(LLM {len(test_1000):,}건 층화)",
    checks=[ft_check, llm_check], stage="최종",
    assumptions={
        "3부 기준선": base6["name"],
        "잘못 올린 리뷰": REVIEW_COST, "놓친 불만": MISSED_COMPLAINT,
        "미세 조정": f"학습 {config.FT_ROWS:,}건 층화 · "
                  f"{config.FT_EPOCHS}에폭 · 학습률 {config.FT_RATE:g}"
                  f" · seed {', '.join(map(str, config.FT_SEEDS))}",
        "LLM 표본": f"테스트 {len(test_1000):,}건 층화 × {LLM_RUNS}회",
        "단가": f"표준 입력 $0.30·출력 $2.50(100만 토큰당), "
              f"확인 {API_PRICE_DATE}",
        "환율": f"{WON_PER_DOLLAR:,}원/달러(한국은행 매매기준율 "
              f"{RATE_DATE})",
        "아슬아슬 문턱": "max(폭의 10%, 한 건 값의 2배)",
        "표본 평가": "같은 표본 짝지은 부트스트랩 5,000번, seed 42, "
                 "95% 구간이 0을 품으면 흔들림 안(결정 145)"},
    packages=("scikit-learn", "torch", "transformers", "google-genai"))
print("1~4줄째: 3~6장 판정(저장소 기본값)")
