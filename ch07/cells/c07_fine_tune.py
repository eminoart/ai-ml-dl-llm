# 검증 PC(CPU 4코어) 약 55분(seed 하나에 약 18분). GPU면 훨씬
# 짧다. USE_SAVED = True면 몇 초(책이 저장한 확률·손실을 읽음).
# 이 한 곳만 바꾸면 c13(오염 실험)도 같은 값을 따른다
from review_kit import config, cost_1000, pick_cut
from review_kit import seconds_text
from review_kit.plm import run_or_saved

USE_SAVED = False
ft_runs, ft_cuts, ft_preds, ft_costs = {}, {}, {}, {}
for seed in config.FT_SEEDS:
    ft_runs[seed] = run = run_or_saved(
        f"small-{seed}", USE_SAVED, config.SMALL_MODEL, ft_train,
        ft_valid, test, seed=seed, rate=config.FT_RATE)
    # 임곗값은 6장처럼 검증 표본의 가정 비용으로 고른다
    ft_cuts[seed], _ = pick_cut(y_fv, run.valid["proba"])
    ft_preds[seed] = run.test["proba"].to_numpy() >= ft_cuts[seed]
    ft_costs[seed] = cost_1000(y_test, ft_preds[seed])
    print(f"seed {seed}: 가장 좋은 에폭 {run.best_epoch} · 임곗값 "
          f"{ft_cuts[seed]:.2f} · 테스트 1,000건당 {ft_costs[seed]:,}원"
          f" · 학습 {seconds_text(run.seconds)}"
          f"({run.settings['device']})")
print(ft_runs[42].history.round(4).to_string(index=False))
