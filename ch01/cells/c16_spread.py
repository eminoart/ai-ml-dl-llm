from review_kit import rate_spread

# seed 0~19로 나눠 세 세트의 구매 비율 최소·최대를 본다
spread = rate_spread(clean, "Revenue", seeds=range(20))
