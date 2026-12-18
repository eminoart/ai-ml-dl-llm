# 가운데 회차의 답을 확신도(buy_prob) 구간으로 나눠 실제 구매 비율을 본다
middle = answers[answers["run"] == mid_run].set_index("id")
middle["실제 구매"] = test_300["Revenue"]
middle["구간"] = pd.cut(middle["buy_prob"], [0, 0.2, 0.5, 1.01],
                       right=False,
                       labels=["0~0.2 미만", "0.2~0.5 미만", "0.5 이상"])
calib = middle.groupby("구간", observed=False).agg(**{
    "건수": ("실제 구매", "size"),
    "평균 확신도": ("buy_prob", "mean"),
    "실제 구매 비율": ("실제 구매", "mean")})
print(calib.round(3))
