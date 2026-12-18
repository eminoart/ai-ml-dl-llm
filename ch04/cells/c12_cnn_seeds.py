# 검증 PC(CPU 4코어) 약 5분. USE_SAVED = True면 몇 초
# seed만 바꿔 두 번 더 배운다(42는 앞 셀). 흔들림 폭을 재려고
key, weight = weights[cnn_label]
cnn_runs, rows = {42: cnns[cnn_label]}, []
for seed in (43, 44):
    cnn_runs[seed] = cnn_or_saved(
        f"{key}-{seed}", USE_SAVED, maps[train_rows], y_train,
        maps[valid_rows], y_valid, seed=seed, weight=weight,
        device=device)
for seed, model in cnn_runs.items():
    rows.append({"seed": seed, "최저 에폭": model.best_epoch,
                 "학습(초)": round(model.seconds),
                 **wafer_scores(y_valid,
                                model.predict(maps[valid_rows]))})
print(pd.DataFrame(rows).round(3).to_string(index=False))
