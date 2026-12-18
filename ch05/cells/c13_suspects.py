from review_kit import conflict_pair, label_conflicts, suspect_labels

# 규칙 ②: 줄이기 전 맵 지문이 같은데 라벨이 다른 맵(전체 데이터)
conflicts = label_conflicts(info)
print(f"지문이 같은데 라벨이 다른 맵: {len(conflicts)}장"
      f"(지문 {info['digest'].iloc[conflicts].nunique()}개)")
# 규칙 ①: 세 방법이 모두 같은 답인데 라벨과 다름(200장 표본)
suspects = suspect_labels(y, preds, test_200, conflicts)
print(suspects.to_string(index=False))
# 갤러리: 규칙 ① 맵 넷까지 + 규칙 ② 한 쌍(같은 맵, 다른 라벨)
pair = conflict_pair(info, conflicts)
gallery = [*suspects.loc[suspects["규칙 ①"], "id"][:4], *pair]
titles = []
for i in gallery:
    why = ("규칙 ② 같은 맵" if i in pair else "세 방법 모두 "
           + suspects.set_index("id").loc[i, "모두 낸 답"])
    titles.append(f"라벨 {CLASSES[y[i]]}\n{why}")
wafer_grid(maps[gallery], titles, columns=3)
# 참고(결정 130): 의심 표본을 빼고 다시 채점. 판정은 원래 라벨로
keep = ~np.isin(test_200, suspects["id"])
print(f"의심 표본 {int((~keep).sum())}장을 빼면 결함 8종 평균 재현율:")
for name, pred in preds.items():
    print(f"  {name} {defect_recall(y200, pred):.3f} → "
          f"{defect_recall(y200[keep], pred[keep]):.3f}")
