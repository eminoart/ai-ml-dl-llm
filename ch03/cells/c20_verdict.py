from review_kit import GEMINI_MODEL, record_verdict
from review_kit import bootstrap_diff, row_costs
from review_kit.compare import verdict_lines

COST = "1,000건당 가정 비용(원)"


def verdict_parts(checks, compare, best_name):
    """판정 세 마디(본 차이 / 고른 방법 / 다시 볼 조건)와 주의 한 줄"""
    names = [best_name] + [c["short"] for c in checks]
    costs = ", ".join(f"{name} {cost:,}원" for name, cost
                      in zip(names, compare[COST][1:]))
    seen = [f"1,000건당 가정 비용은 {costs}입니다."]
    groups = (("범위를 넘어 낮음", "비용을 흔들림 범위를 넘어 줄였습니다"),
              ("흔들림 안", f"{best_name}보다 비용을 줄였다고 할 수 "
                          "없습니다(규칙 표기 '흔들림 안')"),
              ("범위를 넘어 높음", "비용이 흔들림 범위를 넘어 더 듭니다"))
    for result, said in groups:
        same = "·".join(c["short"] for c in checks
                        if c["result"] == result)
        if same:
            seen.append(f"{same}은 {said}.")  # 이름이 영문이라 '은'
    for c in checks:
        if c["rule"] == "같은 표본 비교":  # 표본으로만 잰 방법
            seen.append(
                f"{c['short']}은 {c['same_n']}건으로만 "
                f"재서 같은 {c['same_n']}건 {best_name} "
                f"{c['base_same']:,}원과 견줬습니다({c['runs']}회 "
                f"{c['low']:,}~{c['high']:,}원).")
    won = [c["short"] for c in checks if c["result"] == "범위를 넘어 낮음"]
    pick = (f"{'·'.join(won)}입니다." if won else
            f"{best_name}입니다. 딥러닝·LLM은 쓰지 않습니다.")
    revisit = ("놓친 구매 값 같은 가정 단가(책의 가정)가 바뀌면 판정이 "
               "바뀔 수 있어 다시 잽니다.")
    return verdict_lines(" ".join(seen), pick, revisit), revisit, None


# 판정 규칙: 흔들림 범위를 넘어 이겨야 '필요'
# 근거는 c19의 checks(LLM은 같은 300건 비교가 주, 범위 겹침이 보조)
verdict, revisit, caveat = verdict_parts(checks, compare, best_name)
won = [c for c in checks if c["result"] == "범위를 넘어 낮음"]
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
               checks=checks, revisit=revisit, caveat=caveat)
