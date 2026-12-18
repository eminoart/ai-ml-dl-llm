from review_kit import loss_plot, pick_threshold, total_cost, train_mlp

# 같은 신경망을 숫자 열 크기를 맞추지 않고(scale=False) 배운다
raw = train_mlp(X_train, y_train, X_valid, y_valid, scale=False)
loss_plot({"크기 맞춤": mlp.history, "크기 안 맞춤": raw.history})
for name, model in [("크기 맞춤", mlp), ("크기 안 맞춤", raw)]:
    proba = model.predict_proba(X_valid)[:, 1]
    cut, _ = pick_threshold(y_valid, proba, show=False)
    print(f"{name}: 최저 에폭 {model.best_epoch}, 학습 "
          f"{model.seconds:.1f}초, 검증 가정 비용 "
          f"{total_cost(y_valid, proba >= cut):,}원(임곗값 {cut:.2f})")
