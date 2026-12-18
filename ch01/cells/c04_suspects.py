from review_kit import leak_suspects

# 열 하나만으로 Revenue를 얼마나 잘 가르는지 큰 순서로 본다
suspects = leak_suspects(df, "Revenue")
