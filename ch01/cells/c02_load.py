from review_kit import add_checkout_duration, load_shoppers

# 배포처에서 CSV를 받아 표(DataFrame)로 읽는다
df = load_shoppers()
# 열 하나를 덧붙인다(어떤 열인지는 점검표를 본 뒤 밝힌다)
df = add_checkout_duration(df)
# shape는 (행 수, 열 수)
print(df.shape)
