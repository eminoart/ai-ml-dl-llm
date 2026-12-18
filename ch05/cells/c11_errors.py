from review_kit import answer_title, confused_pairs, disagreements
from review_kit import most_common, wafer_grid

# LLM은 세 번 중 가장 많이 나온 답, CNN은 4장의 가운데 seed
preds = {"손": same["손 특징"], "CNN": same[f"CNN seed {CNN_MID}"],
         "LLM": most_common(answers).loc[test_200].to_numpy()}
table = disagreements(y, preds, test_200)
print(f"세 방법의 답이 갈린 맵: {len(table)}장 / 200장"
      f"(셋 다 다름 {int((table['답_종류'] == 3).sum())}장)")
# 오류 분석: 갈린 맵 12장을 직접 본다(셋 다 다른 맵부터)
picked = table.head(12)
wafer_grid(maps[picked["id"]],
           [answer_title(row["정답"], row[list(preds)])
            for _, row in picked.iterrows()])
# 세 방법을 합쳐 가장 많이 틀린 (정답, 예측) 쌍 다섯
print(confused_pairs(y, preds, test_200).to_string(index=False))
scratch = y200 == CLASSES.index("Scratch")
print(f"Scratch {scratch.sum()}장 중 맞힌 수:",
      {name: int((pred[scratch] == y200[scratch]).sum())
       for name, pred in preds.items()})
