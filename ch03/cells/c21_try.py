from review_kit import costs_at, llm_predict, row_to_text
from review_kit import show_checks, verdict_checks

# 고쳐 보기: 놓친 구매를 20,000원 → 40,000원으로 바꾸면 판정이 바뀌나
MISSED = 40_000  # 쿠폰 5,000원은 그대로
# 다시 학습하지 않고 앞 셀의 확률·저장 응답으로 다시 채점한다.
# 가정이 바뀌었으니 임곗값은 검증 세트에서 다시 고른다
tests = [(y, best.predict_proba(X)[:, 1])
         for y, X in [(y_test, X_test), (y300, X300)]]
rf_cut_new, rf_new = costs_at(
    y_valid, best.predict_proba(X_valid)[:, 1], fold_probas + tests,
    missed=MISSED)
*rf_new, rf_test, same_new = rf_new  # 5조각, 테스트, 같은 300건
mlp_new = []
for model in mlps.values():  # seed마다 임곗값을 다시 고른다
    mlp_new += costs_at(y_valid, model.predict_proba(X_valid)[:, 1],
                        [(y_test, model.predict_proba(X_test)[:, 1])],
                        missed=MISSED)[1]
valid_llm = llm_predict(valid_100.apply(row_to_text, axis=1), shots,
                        cache="ch03-valid")
runs_llm = [(y300, part["buy_prob"].fillna(0))
            for _, part in answers.groupby("run")]
llm_cut_new, llm_new = costs_at(
    y100, valid_llm["buy_prob"].fillna(0), runs_llm, missed=MISSED)
print(f"놓친 구매 {MISSED:,}원 · 새 임곗값 {best_name} "
      f"{rf_cut_new:.2f}, LLM {llm_cut_new:.2f}")
rows_new = [
    {"name": best_name, "kind": "전통 ML", "mid": rf_test},
    {"name": "PyTorch MLP", "kind": "딥러닝", "mid": sorted(mlp_new)[1]},
    {"name": f"LLM {chosen}", "kind": "LLM", "mid": sorted(llm_new)[1],
     "base_same": same_new, "same_n": 300, "runs": len(llm_new)}]
for row, costs in zip(rows_new, (rf_new, mlp_new, llm_new)):
    row.update(low=min(costs), high=max(costs))
    print(f"{row['name']}: 1,000건당 {row['mid']:,}원"
          f"(범위 {row['low']:,}~{row['high']:,}원)")
checks_new = verdict_checks(rows_new)
show_checks(checks_new, best_name)
moved = [f"{new['short']} {old['result']} → {new['result']}"
         for new, old in zip(checks_new, checks)
         if new["result"] != old["result"]]
print("20,000원일 때와 비교:", ", ".join(moved) or "판정 그대로")
