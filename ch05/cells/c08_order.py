from review_kit import answer_table, changed_share, defect_recall

# 같은 예시 9장을 거꾸로 놓으면 답이 바뀌나(200장 중 40장, 1회)
order_40 = class_rows(y, test_200,
                      {0: 8, **dict.fromkeys(range(1, 9), 4)})
flipped = wafer_predict(maps, order_40, examples[::-1],
                        kind="few-reversed", cache="ch05-test")
runs = answer_table(answers).loc[order_40]  # 같은 순서 1·2·3회차
print("거꾸로 대 같은 순서 1·2·3회차, 답이 바뀐 맵:", " · ".join(
    f"{changed_share(flipped['pred'], runs[r]):.1%}" for r in runs))
# 견줄 것: 순서는 그대로 두고 다시 물었을 때 바뀐 맵(원래 흔들림)
print("같은 순서끼리(1-2 · 1-3 · 2-3회차), 답이 바뀐 맵:", " · ".join(
    f"{changed_share(runs[a], runs[b]):.1%}"
    for a, b in [(1, 2), (1, 3), (2, 3)]))
y40 = y[order_40]
print(f"40장 결함 8종 평균 재현율: 같은 순서 1회차 "
      f"{defect_recall(y40, runs[1]):.3f}, 거꾸로 "
      f"{defect_recall(y40, flipped['pred']):.3f}")
