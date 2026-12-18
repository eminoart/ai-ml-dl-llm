# 검증 PC(CPU 4코어) 약 15초: 6장 모델만 5조각으로 다시 잰다
import numpy as np
import pandas as pd
from review_kit import (boot_text, bootstrap_diff, cost_1000,
                        fold_costs, pick_cut)
from review_kit.compare import judge
from review_kit.score import row_costs

# 앞 절 셀(c17)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("llm_check", "morph_model")):
    raise RuntimeError("고쳐 보기는 c17 셀까지 먼저 실행하세요")

# 고쳐 보기: 놓친 불만 한 건을 5,000원 → 10,000원으로 바꾸면?
MISSED = 10_000  # 잘못 올린 리뷰 한 건 1,000원은 그대로
# 다시 배우거나 묻지 않는다. 임곗값만 검증 세트에서 다시 고른다
cut6, _ = pick_cut(valid["label"], morph_model.predict_proba(m_valid)[
    :, 1], missed=MISSED)
both = pd.concat([m_train, m_valid]).to_numpy()
y_both = np.concatenate([train["label"], valid["label"]])
folds, _ = fold_costs(morph_model, both, y_both, cut6, missed=MISSED)
new_base = {"name": "형태소 단위", "low": min(folds), "high": max(folds),
            "cost_1000": cost_1000(y_test, morph_test >= cut6,
                                   missed=MISSED)}
new_ft = []
for seed, run in ft_runs.items():
    cut, _ = pick_cut(y_fv, run.valid["proba"], missed=MISSED)
    new_ft.append(cost_1000(y_test, run.test["proba"] >= cut,
                            missed=MISSED))
new_runs = run_scores(answers, y_by_row, lambda y, p: cost_1000(
    y, p, missed=MISSED))
new_llm = new_runs["가정 비용"]
same_flag = morph_test[rows_1000] >= cut6
same_base = cost_1000(y_1000, same_flag, missed=MISSED)
# LLM은 같은 1,000건 짝지은 부트스트랩도 새 금액으로(결정 145)
mid_run = int(new_runs.sort_values("가정 비용").iloc[1]["회차"])
mine = answers.loc[answers["run"] == mid_run, "pred"]
pair = [row_costs(y_1000, p, REVIEW_COST, MISSED)
        for p in (mine, same_flag)]
new_boot = bootstrap_diff(*pair)
# 가운데 값과 최소~최대로 다시 판정한다(c16과 같은 방식)
mid_ft, mid_llm = sorted(new_ft)[1], int(new_llm.median())
checks = {
    "미세 조정": judge(dict(ft_row, cost_1000=mid_ft, low=min(new_ft),
                         high=max(new_ft)), new_base),
    "LLM": judge(dict(llm_row, cost_1000=mid_llm, low=new_llm.min(),
                      high=new_llm.max(), base_same=same_base,
                      bootstrap=new_boot), new_base)}
print(f"6장 형태소 단위: 임곗값 {cut6:.2f} · 1,000건당 "
      f"{new_base['cost_1000']:,}원(범위 {min(folds):,}~{max(folds):,})")
print(f"미세 조정 seed 3개 {min(new_ft):,}~{max(new_ft):,}원 · LLM 3회 "
      f"{new_llm.min():,}~{new_llm.max():,}원(같은 1,000건 6장 "
      f"{same_base:,}원)")
print(f"LLM {mid_run}회차 − 6장(같은 1,000건 다시 뽑기 "
      f"{new_boot['n']:,}번, seed {new_boot['seed']}): "
      f"{boot_text(new_boot)}")
for name, check in checks.items():
    before = ft_check if name == "미세 조정" else llm_check
    print(f"놓친 불만 {MISSED:,}원: {name} '{check['result']}' · "
          f"{MISSED_COMPLAINT:,}원일 때 '{before['result']}'")
