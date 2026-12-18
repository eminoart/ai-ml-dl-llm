from review_kit import (boot_text, bootstrap_diff, close_limit,
                        is_close, is_win, one_sample_step,
                        record_verdict)
from review_kit.compare import rough_won, verdict_lines
from review_kit.score import row_costs


def cost_said(check, base_name):
    """비용이 줄었는지를 쉬운 말로(규칙 표기는 괄호에만)"""
    if is_win(check):
        return "비용을 흔들림 범위를 넘어 줄였습니다"
    if check["result"] == "흔들림 안":
        return (f"{base_name}보다 비용을 줄였다고 할 수 없습니다"
                "(규칙 표기 '흔들림 안')")
    return "비용이 흔들림 범위를 넘어 더 듭니다"


def sample_said(check, n_llm):
    """표본으로만 잰 LLM: 같은 표본 3회와 다시 뽑은 구간"""
    same = check["base_same"]
    if check["high"] < same:
        side = "3회 모두 기준선보다 쌌지만 "
    elif check["low"] > same:
        side = "3회 모두 기준선보다 비쌌지만 "
    else:
        side = ""
    boot = check["bootstrap"]
    return (f"같은 {n_llm}에서 LLM 3회는 {check['low']:,}~"
            f"{check['high']:,}원, 기준선은 {same:,}원입니다. {side}"
            f"리뷰를 다시 뽑은 95% 구간({boot['low']:+,}~"
            f"{boot['high']:+,}원)이 0을 "
            + ("품어 " if boot["low"] <= 0 <= boot["high"] else
               "품지 않아 ") + f"LLM은 {cost_said(check, '기준선')}.")


def verdict_parts(checks, rows, base6, kind, n_llm, fees):
    """판정 세 마디(본 차이 / 고른 방법 / 다시 볼 조건)와 주의 한 줄"""
    ft_check, llm_check = checks
    ft_row, llm_row = rows
    seen = (f"1,000건당 가정 비용은 기준선(형태소 TF-IDF) "
            f"{base6['cost_1000']:,}원, 미세 조정(KoELECTRA-small) "
            f"{ft_row['cost_1000']:,}원(seed 3개 {ft_row['low']:,}~"
            f"{ft_row['high']:,}원)입니다. 미세 조정은 "
            f"{cost_said(ft_check, '기준선')}. "
            + sample_said(llm_check, n_llm))
    picks = []
    # 이긴 방법에만 API 요금까지 더한 1,000건당 총비용
    for check, row in zip(checks, rows):
        if is_win(check):
            fee = fees[row["short"]]
            total = row["cost_1000"] + fee
            picks.append(f"{row['short']}(API 요금까지 1,000건당 "
                         f"{total:,}원, 요금 {fee:,}원)")
    pick = (" · ".join(picks) + "입니다." if picks else
            "기준선(형태소 TF-IDF)을 그대로 씁니다.")
    if not is_win(llm_check):
        pick += f" LLM({kind}-shot)은 쓰지 않습니다."
    revisit = (f"LLM은 {n_llm} 표본이라 리뷰를 다시 뽑으면 뒤집힐 수 "
               "있습니다. 학습용 정답 데이터가 없거나 빨리 시작해야 "
               "하면 LLM을 다시 봅니다.")
    caveat = None
    same = llm_check["base_same"]
    if llm_check["result"] == "흔들림 안" and (
            llm_check["high"] < same or llm_check["low"] > same):
        side = "쌌" if llm_check["high"] < same else "비쌌"
        caveat = (f"LLM은 같은 {n_llm}에서 3회 모두 기준선보다 "
                  f"{side}지만 짝지어 다시 뽑은 95% 구간이 0을 품어 "
                  f"'흔들림 안'입니다. '비슷하다'가 아니라 '{n_llm}"
                  "으로는 가를 수 없다'로 읽습니다.")
    return verdict_lines(seen, pick, revisit), revisit, caveat


# 판정: 무거운 방법이 3부 기준선을 범위를 넘어 이기는가
boot = llm_check["bootstrap"]  # c16에서 잰 짝지은 부트스트랩
fees = {"미세 조정": 0, "LLM": won(fee_1000)}
verdict, revisit, caveat = verdict_parts(
    (ft_check, llm_check), (ft_row, llm_row), base6, kind, n_llm, fees)
if caveat:  # 12장 지도가 이 칸에 '*'를 붙인다
    llm_check["caveat"] = caveat
print(verdict)
# 미세 조정(테스트 전체): 아슬아슬할 때만 부트스트랩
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
# LLM(표본 1,000건): 문턱과 상관없이 늘 짝지은 부트스트랩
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
elif llm_check["high"] < llm_check["base_same"]:  # 3회 모두 더 쌈
    llm_said = "더 쌌지만 표본이 작아 이겼다고 할 수 없었습니다"
elif llm_check["result"] == "흔들림 안":
    llm_said = "기준선과 갈리지 않아 이겼다고 할 수 없었습니다"
else:
    llm_said = "기준선보다 비싸 쓰지 않았습니다"
interview = ("더 큰 모델은 같은 시험지에서 이긴 만큼만, 한 건 값까지 "
             "따져서 씁니다. 리뷰 4만 건 시험지에서 미세 조정한 작은 "
             f"모델은 {ft_said}, LLM은 같은 {n_llm}에서 {llm_said}.")
print("면접 답변:", interview)
record_verdict(
    3, 7, final, verdict, interview,
    models={"전통 ML": base6["name"],
            "딥러닝": f"{config.SMALL_MODEL[0]}@{config.SMALL_MODEL[1]}",
            "LLM": f"{GEMINI_MODEL} {kind}-shot"},
    task="상품 리뷰에서 불만 리뷰 고르기",
    data=f"bab2min 네이버 쇼핑 리뷰, 6장과 같은 나누기, 테스트 "
         f"{len(test):,}건(LLM {len(test_1000):,}건 층화)",
    checks=[ft_check, llm_check], stage="최종", revisit=revisit,
    caveat=caveat,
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
                 "95% 구간이 0을 품으면 흔들림 안"},
    packages=("scikit-learn", "torch", "transformers", "google-genai"))
print("1~4줄째: 3~6장 판정(저장소 기본값)")
