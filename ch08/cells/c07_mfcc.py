# 검증 PC 약 1분: 두 모델을 배우고 화자 묶음 5조각으로 다시 배운다
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from review_kit import seconds_text
from review_kit.audio import (fit_run, fold_costs, keep_run, mfcc_stats,
                              one_by_one, run_choice)

candidates = {
    "로지스틱 회귀": make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000)),
    "랜덤 포레스트": RandomForestClassifier(
        n_estimators=300, random_state=config.SEED, n_jobs=-1)}
tried = {}
for name, model in candidates.items():
    run = fit_run(f"MFCC + {name}", model, features, samples)
    tried[name] = (run, run_choice(run, labels))
    print(f"{name}: 임곗값 {tried[name][1]['cut']:.2f} · 검증 1,000건당 "
          f"{tried[name][1]['valid_cost']:,}원")
# 검증 가정 비용이 낮은 쪽을 4부 기준선(전통 ML 대표)으로
best = min(tried, key=lambda name: tried[name][1]["valid_cost"])
mfcc_run, mfcc_pick = tried[best]
mfcc_folds = fold_costs(mfcc_run, labels, mfcc_pick["cut"])
# ARS에서 걸리는 시간: 녹음 한 건 → MFCC → 답(한 건씩 20번의 가운데)
mfcc_run.one_seconds = one_by_one(
    lambda y: mfcc_run.model.predict_proba(mfcc_stats(y)[None]),
    clips[test_rows])
mfcc_run.settings = {"model": best, "mfcc_seconds": round(mfcc_seconds,
                     1), "device": "CPU"}
print(f"고른 모델 {best}: 테스트 1,000건당 {mfcc_pick['cost']:,}원"
      f"(화자 5조각 {min(mfcc_folds):,}~{max(mfcc_folds):,}원) · 넘김 "
      f"{mfcc_pick['넘김']:.1%} · 잘못 {mfcc_pick['잘못']:.1%}")
print(f"학습 {seconds_text(mfcc_run.fit_seconds)} · 1건 응답 "
      f"{mfcc_run.one_seconds:.3f}초(CPU)")
keep_run(mfcc_run, "mfcc")
