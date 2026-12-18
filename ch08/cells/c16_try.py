# 검증 PC 몇 초: 다시 배우거나 묻지 않고 임곗값과 채점만 다시 한다
from review_kit.audio import fold_costs, llm_choice, run_choice

# 앞 절 셀(c15)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("llm_check", "deep_check")):
    raise RuntimeError("고쳐 보기는 c15 셀까지 먼저 실행하세요")

# 고쳐 보기: 잘못 알아들음 한 건을 5,000원 → 10,000원으로 바꾸면?
WRONG = 10_000  # 넘김 500원은 그대로
again = {}
for key, row, run in (("MFCC", base, mfcc_run),
                      ("wav2vec2", deep, w2v_run)):
    pick = run_choice(run, labels, wrong=WRONG)
    folds = fold_costs(run, labels, pick["cut"], wrong=WRONG)
    again[key] = (pick, dict(row, cost_1000=pick["cost"],
                             low=min(folds), high=max(folds)))
new_llm = llm_choice(llm_valid, llm_test, labels, wrong=WRONG)
new_base = again["MFCC"][1]
new_order = new_llm["runs"]["가정 비용"]
new_boot = bootstrap_diff(*(
    ars_costs(y_test, p["done"], wrong=WRONG)
    for p in (new_llm, again["MFCC"][0])))
checks = {
    "딥러닝": judge(again["wav2vec2"][1], new_base),
    "LLM": judge(dict(llm_row, cost_1000=new_llm["cost"],
                      low=int(new_order.min()),
                      high=int(new_order.max()),
                      base_same=new_base["cost_1000"],
                      bootstrap=new_boot), new_base)}
for key, (pick, row) in again.items():
    print(f"{key}: 임곗값 {pick['cut']:.2f} · 1,000건당 "
          f"{pick['cost']:,}원(범위 {row['low']:,}~{row['high']:,})")
print(f"LLM: 임곗값 {new_llm['cut']:.2f} · 3회 {new_order.min():,}~"
      f"{new_order.max():,}원 · 다시 뽑기 {boot_text(new_boot)}")
for name, check in checks.items():
    before = deep_check if name == "딥러닝" else llm_check
    print(f"잘못 알아들음 {WRONG:,}원: {name} '{check['result']}' · "
          f"{config.WRONG_COST:,}원일 때 '{before['result']}'")
