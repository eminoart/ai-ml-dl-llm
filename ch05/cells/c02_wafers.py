from review_kit import group_split, load_wafers, thin_normal

# 4장 캐시(wm811k-32.npz)를 읽는다. 없으면 4장 c02처럼 받아 만든다
maps, info = load_wafers()
y = info["label"].to_numpy()  # 0 정상(none), 1~8 결함 패턴
lots = info["lotName"].to_numpy()
# 4장과 같은 로트 단위 60/20/20, 학습 세트의 정상은 25%만 남긴다
train_rows, valid_rows, test_rows = group_split(y, lots)
NORMAL_KEEP = 0.25
train_rows = thin_normal(train_rows, y, NORMAL_KEEP)
y_train, y_test = y[train_rows], y[test_rows]
print(f"학습 {len(train_rows):,}장 · 검증 {len(valid_rows):,}장 · "
      f"테스트 {len(test_rows):,}장")
