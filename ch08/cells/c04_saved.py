import pandas as pd
from review_kit import config
from review_kit.compare import read_verdicts
from review_kit.report import show

# 짧은 길: 저장 비교표와 판정(책이 실행한 결과)
show(pd.read_csv(config.SAVED_DIR / "ch08-compare.csv"))
front8 = read_verdicts().query("chapter == 8").iloc[0]
print(front8["verdict"])
print("면접 답변:", front8["interview"])
