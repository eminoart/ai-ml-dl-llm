import matplotlib.pyplot as plt
from review_kit import use_korean_font

use_korean_font()
# 살피기는 학습 세트로만 한다. 구매/비구매 개수를 막대로
train["Revenue"].value_counts().plot.bar(title="학습 세트 구매 여부",
                                         rot=0)
plt.ylabel("세션 수")
plt.show()
