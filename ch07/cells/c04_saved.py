import pandas as pd
from review_kit import config
from review_kit.compare import read_verdicts
from review_kit.report import show

# 짧은 길: 미세 조정 줄까지 채운 저장 비교표(책이 실행한 결과)
show(pd.read_csv(config.SAVED_DIR / "ch07-compare.csv"))
final7 = read_verdicts().query("chapter == 7").iloc[0]
print(final7["verdict"])
print("면접 답변:", final7["interview"])
