# 검증 PC(CPU 4코어) 약 2분 반. USE_SAVED = True면 몇 초
# 맵을 90도 단위로 돌리고 좌우로 뒤집어 배우면(데이터 증강) 어떻게 되나
# 패턴 이름은 맵을 돌려도 바뀌지 않는다(가장자리 고리는 돌려도 고리)
turned = cnn_or_saved(
    f"{key}-42-augment", USE_SAVED, maps[train_rows], y_train,
    maps[valid_rows], y_valid, seed=SEED, weight=weight,
    augment=True, device=device)
for name, model in [("증강 없음", cnn_runs[42]), ("증강", turned)]:
    scores = wafer_scores(y_valid, model.predict(maps[valid_rows]))
    print(f"{name}(seed 42): 최저 에폭 {model.best_epoch}, 학습 "
          f"{model.seconds:.0f}초, 검증 세트 결함 8종 평균 재현율 "
          f"{scores['결함 8종 평균 재현율']:.3f}, 정상→불량 "
          f"{scores['정상→불량 비율']:.3f}")
