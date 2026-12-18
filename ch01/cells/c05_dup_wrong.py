from review_kit import SEED, split_save

# 틀린 순서: 중복 행을 지우지 않고 바로 나눈다
train_d, valid_d, test_d = split_save(df, "Revenue", seed=SEED)
# merge는 모든 열 값이 똑같은 행끼리 짝짓는다
same = test_d.merge(train_d.drop_duplicates(), how="inner")
print("학습 세트에 똑같은 행이 있는 테스트 행:", len(same))
