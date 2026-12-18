import matplotlib.pyplot as plt

# groupby는 Month 값마다 묶어 Revenue 평균(구매율)을 낸다
rate = train.groupby("Month")["Revenue"].mean()
print(rate.round(3))
rate.plot.bar(title="월별 구매율", rot=0)
plt.show()
