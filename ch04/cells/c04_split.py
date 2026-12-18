from review_kit import group_split, shared_lots, split_table
from review_kit import thin_normal

# 같은 로트 안에 같은 결함이 몰려 있나: 로트·패턴별 장 수 상위 3
defects = info[info["label"] > 0]
print(defects.groupby(["lotName", "pattern"]).size().nlargest(3))
# 로트 단위 60/20/20: 같은 로트의 웨이퍼는 한 세트에만 들어간다
train_rows, valid_rows, test_rows = group_split(y, lots)
split_table(info, (train_rows, valid_rows, test_rows))
print("학습·테스트 양쪽에 든 로트:",
      shared_lots(lots, train_rows, test_rows))
# 파일에 들어 있던 원래 나눔(Training/Test)은 어땠나
given = info.groupby("lotName")["given"].nunique()
print("원래 나눔에서 두 쪽에 걸친 로트:", int((given > 1).sum()))
# 학습 세트의 정상만 25%를 남긴다(CPU로도 CNN이 몇 분에 끝나게)
# 검증·테스트 세트는 자연 비율(정상 약 85%) 그대로 둔다
NORMAL_KEEP = 0.25
before = len(train_rows)
train_rows = thin_normal(train_rows, y, NORMAL_KEEP)
y_train, y_valid, y_test = y[train_rows], y[valid_rows], y[test_rows]
print(f"학습 세트 {before:,} → {len(train_rows):,}장"
      f"(정상 {(y_train == 0).sum():,}장)")
