from review_kit import confusion_plot

# 실제 패턴(행)마다 어느 패턴으로 예측했나. 대각선이 패턴별 재현율
share = confusion_plot(y_test, preds["손 특징"], CLASSES,
                       f"손 특징 · {hand_name} · 테스트 세트")
# 가장 많이 헷갈린 쌍 셋(대각선을 뺀 칸 중 비율이 큰 것)
pairs = share.stack()
pairs = pairs[[a != b for a, b in pairs.index]].nlargest(3)
for (actual, guess), rate in pairs.items():
    print(f"실제 {actual} → {guess}로 예측: {rate:.1%}")
