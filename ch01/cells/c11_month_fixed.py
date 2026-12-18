# 표에 적힌 그대로의 달 이름(6월만 June)을 달 순서로 둔다
order = ["Jan", "Feb", "Mar", "Apr", "May", "June",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# reindex는 이 순서로 다시 줄 세운다. 없는 달은 빈칸(NaN), 개수는 0
rate = train.groupby("Month")["Revenue"].mean()  # c10을 건너뛰어도 되게
rate = rate.reindex(order)
print(train["Month"].value_counts().reindex(order, fill_value=0))
rate.plot.bar(title="월별 구매율(달 순서)", rot=0)
plt.show()
