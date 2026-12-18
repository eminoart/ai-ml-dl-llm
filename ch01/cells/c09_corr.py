from review_kit import CODE_COLUMNS, corr_heatmap

# 범주 코드 열은 숫자 크기에 뜻이 없어 빼고 상관계수(corr)를 그린다
corr = corr_heatmap(train.drop(columns=CODE_COLUMNS))
print(corr["Revenue"].sort_values(ascending=False).round(2).head(4))
