from review_kit import GEMINI_MODEL, record_verdict
from review_kit import bootstrap_diff, row_costs
from review_kit.compare import overlap_text, reason_text

COST, SPAN = "1,000건당 가정 비용(원)", "흔들림 범위(원)"

# 판정 규칙(결정 118): 흔들림 범위를 넘어 이겨야 '필요'
# 근거는 c19의 checks(LLM은 같은 300건 비교가 주, 범위 겹침이 보조)
trad, heavy = compare.iloc[1], compare.iloc[2:]
won = [c for c in checks if c["result"] == "범위를 넘어 낮음"]
need = ("딥러닝·LLM이 필요 없습니다" if not won else
        "·".join(c["short"] for c in won) + " 쪽이 필요합니다")
parts = []
for check, cost in zip(checks, heavy[COST]):
    part = (f"{check['short']} {cost:,}원은 "
            f"{reason_text(check, best_name)}이라 "
            f"'{check['result']}'입니다.")
    if check["rule"] == "같은 표본 비교":
        part += (f" 보조 근거: {overlap_text(check)}"
                 f"({check['overlap_result']}).")
    parts.append(part)
verdict = (f"이 표에는 {need}. 1,000건당 가정 비용: {best_name} "
           f"{trad[COST]:,}원(흔들림 {trad[SPAN]}원). " + " ".join(parts))
sampled = [c for c in checks if c["rule"] == "같은 표본 비교"]
pick = best_name if not won else won[0]["short"]
interview = ("무거운 방법은 가벼운 방법을 숫자로 이겨야 쓴다고 보고, "
             "같은 분할·같은 가정 비용으로 세 방법을 비교했습니다. ")
if sampled:
    interview += (f"표본으로만 잰 {'·'.join(c['kind'] for c in sampled)}"
                  f"은 같은 {sampled[0]['same_n']}건으로 전통 ML을 "
                  "다시 채점해 견줬습니다. ")
interview += (f"차이가 흔들림 {'안' if not won else '밖'}이라 "
              f"고른 방법은 {pick}입니다.")
print(verdict)
print(interview)
# 보조(판정에는 안 씀): 같은 300건을 방문 단위로 5,000번 다시 뽑아
# 잰 LLM − 전통 ML 차이의 95% 구간. 흔들림 범위에 없는 표본 오차
rf_300 = row_costs(y300, best.predict_proba(X300)[:, 1]
                   >= cuts[best_name])
boots = []
for run, part in answers.groupby("run"):
    llm_300 = row_costs(y300, part["buy_prob"].fillna(0) >= llm_cut)
    boot = {"run": int(run), **bootstrap_diff(llm_300, rf_300)}
    boots.append(boot)
    print(f"같은 300건 LLM {run}회차 − {best_name}: 1,000건당 차이 "
          f"95% 구간 {boot['low']:+,}~{boot['high']:+,}원, "
          f"LLM이 더 쌀 비율 {boot['a_cheaper']:.0%}")
for check in checks:  # 판정 기록에 보조 항목으로 남긴다
    if check["kind"] == "LLM":
        check["bootstrap"] = boots
record_verdict(1, 3, compare, verdict, interview,
               models={"전통 ML": best_name,
                       "딥러닝": "PyTorch MLP 32-16",
                       "LLM": f"{GEMINI_MODEL} {chosen}"},
               task="쇼핑몰 구매 예측(쿠폰 보낼 방문 고르기)",
               data="UCI 쇼핑몰, CheckoutDuration·PageValues 뺌",
               checks=checks)
