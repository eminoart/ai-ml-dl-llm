import matplotlib.pyplot as plt

cols = ["PageValues", "ProductRelated_Duration", "ExitRates"]
# agg로 평균과 중앙값을 나란히 본다(크게 다르면 치우친 열)
print(train[cols].agg(["mean", "median"]).round(3))
# boxplot(by=)는 Revenue 값마다 상자를 따로 그린다
# showfliers=False는 동떨어진 점을 숨겨 상자를 크게 보이게 한다
train.boxplot(column=cols, by="Revenue", layout=(1, 3),
              figsize=(10, 4), showfliers=False, sharey=False)
plt.suptitle("")  # pandas가 붙이는 영문 큰 제목을 지운다
plt.show()
