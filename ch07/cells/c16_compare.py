import datetime
from review_kit import (GEMINI_MODEL, MISSED_COMPLAINT, REVIEW_COST,
                        bootstrap_diff, flag_scores, save_compare,
                        stage_plot)
from review_kit.compare import final_table, judge
from review_kit.score import row_costs

# 6장 표에서 이어 받는 줄: 기준선 두 줄, 단어 목록, 3부 기준선
keep = ("기준선", "단어 목록(형태소", "형태소 단위")
rows = [dict(r, fee="0원") for r in rows6 if r["name"].startswith(keep)]
rows[-1]["verdict"] = "3부 기준선"
# 미세 조정: seed 세 개 중 가운데 값, 범위는 세 값의 최소~최대
mid = sorted(ft_costs, key=ft_costs.get)[1]
found = flag_scores(y_test, ft_preds[mid])
run = ft_runs[mid]  # 시간 칸도 가운데 seed의 값
per_1000 = run.predict_seconds / len(test) * 1000
ft_row = {"name": "미세 조정 KoELECTRA-small(seed 3개)",
          "kind": "딥러닝", "short": "미세 조정",
          "cost_1000": ft_costs[mid], "low": min(ft_costs.values()),
          "high": max(ft_costs.values()), "recall": found["재현율"],
          "precision": found["정밀도"], "fee": "0원",
          "time": f"{seconds_text(run.seconds)} / {per_1000:.1f}초"
                  f"({run.settings['device']})"}
# LLM: 세 번 중 가운데 회차, 범위는 세 회차의 최소~최대
order = llm_runs.sort_values("가정 비용")
middle = order.iloc[1]
n_llm = f"{len(test_1000):,}건"
llm_row = {"name": f"LLM(제미나이 {kind}-shot, {n_llm} × "
                   f"{len(order)}회)",
           "kind": "LLM", "short": "LLM",
           "cost_1000": int(middle["가정 비용"]),
           "low": int(order["가정 비용"].min()),
           "high": int(order["가정 비용"].max()),
           "recall": middle["재현율"], "precision": middle["정밀도"],
           "base_same": base_1000, "same_n": len(test_1000),
           "runs": len(order),
           "fee": f"${fee_1000:.3f}(약 {won(fee_1000):,}원)",
           "time": f"- / {seconds_text(middle['호출 초'])}(호출)"}
# 표본으로만 잰 LLM은 같은 1,000건을 6장 답과 짝지어 다시 뽑는다
# (결정 145, 가운데 회차, 5,000번, seed 42). 구간이 0을 품으면 흔들림 안
llm_pred = answers.loc[answers["run"] == middle["회차"], "pred"]
pair = [row_costs(y_1000, p, REVIEW_COST, MISSED_COMPLAINT)
        for p in (llm_pred, same6["morph"])]
llm_row["bootstrap"] = bootstrap_diff(*pair)
# 판정 칸: 3부 기준선(6장 형태소 단위)과 견준다(결정 118)
ft_check, llm_check = judge(ft_row, base6), judge(llm_row, base6)
ft_row["verdict"], llm_row["verdict"] = (ft_check["result"],
                                         llm_check["result"])
base_cost = cost_1000(y_test, base_pred)
same_ft = [cost_1000(y_1000, ft_preds[s][rows_1000])
           for s in config.FT_SEEDS]
rows += [ft_row,
         {"name": "(참고) KcELECTRA-base(seed 1개)", "cost_1000":
          base_cost, "low": None, "fee": "0원", "time":
          f"{seconds_text(base_run.seconds)} / "
          f"{base_run.predict_seconds / len(test) * 1000:.1f}초"
          f"({base_run.settings['device']})"},
         llm_row,
         {"name": f"(참고) 형태소 단위, LLM과 같은 {n_llm}",
          "cost_1000": base_1000, "low": None},
         {"name": f"(참고) 미세 조정, LLM과 같은 {n_llm}",
          "cost_1000": sorted(same_ft)[1],
          "low": min(same_ft), "high": max(same_ft)}]
final = final_table(rows)
print(f"n={len(y_test):,}(테스트 세트) · LLM만 n={len(test_1000):,}"
      f"(층화 표본, {len(order)}회 범위) · 미세 조정은 seed "
      f"{len(ft_costs)}개 범위 · 실행 {datetime.date.today()}")
print(f"모델: {config.SMALL_MODEL[0]}@{config.SMALL_MODEL[1][:7]} · "
      f"{GEMINI_MODEL} · 단가 확인 {API_PRICE_DATE} · 환율 "
      f"{WON_PER_DOLLAR:,}원/달러({RATE_DATE})")
print(f"가정(출처 없는 책의 가정): 잘못 올린 리뷰 {REVIEW_COST:,}원, "
      f"놓친 불만 {MISSED_COMPLAINT:,}원")
print("설명: 기준선 = 단어별 기여 / 미세 조정 = 이 장에서 다루지 "
      "않음 / LLM = 이유 문장(검증 안 된 설명)")
save_compare(final, "ch07-compare")
stage_plot(final, "3부 최종 비교: 불만 리뷰 고르기",
           skip="기준선(전부 불만 아님)")
