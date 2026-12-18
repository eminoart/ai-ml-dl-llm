import time
from review_kit import compare_plot, compare_table, save_compare
from review_kit import GEMINI_MODEL, seconds_text
from review_kit import show_checks, verdict_checks

costs = final.set_index("모델")["가정 비용(원)"]
mlp_costs = costs.filter(like="MLP").sort_values()
mlp_mid = mlp_costs.index[1]  # 세 번 중 가운데 값의 MLP
start = time.perf_counter()
best.predict_proba(X_test)  # 대표 모델의 테스트 예측 시간을 잰다
rf_time = tuned.set_index("모델").loc[best_name, "학습 시간(초)"]
rf_time += time.perf_counter() - start
n, row = len(y_test), final.set_index("모델")
llm_mid = llm_runs.set_index("회차").loc[mid_run]
# models·cuts·score_table은 c18, mlp_mid는 이 셀 앞부분이 만든 것
# LLM은 300건 표본이라 같은 300건으로 전통 ML·MLP도 다시 채점한다
X300 = test_300.drop(columns="Revenue")
same = score_table({k: models[k] for k in (best_name, mlp_mid)},
                   X300, y300, cuts, show=False)
same = dict(zip(same["모델"], same["가정 비용(원)"]))
rows = [
    {"name": "기준선(아무도 안 산다)", "kind": "기준선",
     "cost_1000": per_1000(costs["기준선"], n), "low": None,
     "pr_auc": row.loc["기준선", "PR-AUC"],
     "recall": row.loc["기준선", "재현율"], "time": "-",
     "cost": "0원 · 조정 없음", "explain": "-"},
    {"name": f"전통 ML({best_name})", "kind": "전통 ML",
     "short": best_name,
     "cost_1000": per_1000(costs[best_name], n),
     "low": min(fold_costs), "high": max(fold_costs),
     "pr_auc": row.loc[best_name, "PR-AUC"],
     "recall": row.loc[best_name, "재현율"],
     "time": seconds_text(rf_time) + "(CPU)",
     "cost": "0원(코랩 무료) · 조정 "
             + seconds_text(tuned["학습 시간(초)"].sum()),
     "explain": "열별 순열 중요도·고객별 SHAP"},
    {"name": "딥러닝(PyTorch MLP)", "kind": "딥러닝",
     "short": "PyTorch MLP",
     "cost_1000": per_1000(costs[mlp_mid], n),
     "low": per_1000(mlp_costs.iloc[0], n),
     "high": per_1000(mlp_costs.iloc[-1], n),
     "pr_auc": row.loc[mlp_mid, "PR-AUC"],
     "recall": row.loc[mlp_mid, "재현율"],
     "time": seconds_text(mlps[mlp_names[mlp_mid]].seconds)
             + "(CPU)",
     "cost": "0원(코랩 무료) · 조정 "
             + seconds_text(mlp.seconds + raw.seconds),
     "explain": "따로 도구가 필요함"},
    {"name": f"LLM({chosen}, 제미나이 API)", "kind": "LLM",
     "short": f"LLM {chosen}",
     "cost_1000": int(llm_mid["1,000건당(원)"]),
     "low": int(llm_runs["1,000건당(원)"].min()),
     "high": int(llm_runs["1,000건당(원)"].max()),
     # 판정 주 규칙: 같은 300건 전통 ML 값이 LLM 3회 범위 안인가
     "base_same": per_1000(same[best_name], 300),
     "same_n": 300, "runs": len(llm_runs),
     "pr_auc": llm_mid["PR-AUC"], "recall": llm_mid["재현율"],
     "time": seconds_text(llm_mid["호출 시간(초)"]) + "(호출 300번)",
     "cost": f"호출 {answers['tries'].sum()}번 · 약 ${dollars:.2f}"
             " · 조정: 검증 호출 200번",
     "explain": f"답마다 이유 문장, 근거 열 "
                f"{mentions.isin(top5).mean():.0%}가 중요도 상위 5열"},
]
compare = compare_table(rows)
checks = verdict_checks(rows)
show_checks(checks, best_name)
# 표 아래 작은 줄: 같은 300건으로 다시 채점한 값
for name, cost in same.items():
    print(f"같은 300건 {name}: 1,000건당 {per_1000(cost, 300):,}원")
print(f"n={n:,}(테스트 세트, 구매 {int(y_test.sum())}건), "
      f"LLM만 n=300(층화, 구매 {int(y300.sum())}건) · LLM 형식 깨짐 "
      f"{int((~answers['ok']).sum())}건 · {GEMINI_MODEL}")
compare_plot(compare)
save_compare(compare, "ch03-compare")
