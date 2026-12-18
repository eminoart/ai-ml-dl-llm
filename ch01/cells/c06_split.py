from review_kit import SEED, split_save

# drop_duplicates는 똑같은 행을 하나만 남기고 지운다
clean = df.drop_duplicates()
print(f"{len(df):,}행 → {len(clean):,}행")
# value_counts(normalize=True)는 값마다 비율을 센다
print(clean["Revenue"].value_counts(normalize=True).round(3))
# 구매 비율을 맞춰(층화) 학습·검증·테스트 60/20/20으로 나눈다
train, valid, test = split_save(clean, "Revenue", seed=SEED)
