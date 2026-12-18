import pandas as pd
from review_kit import config
from review_kit.compare import read_verdicts
from review_kit.report import show

# 짧은 길: 형태소 단위 줄까지 채운 저장 비교표(책이 실행한 결과)
show(pd.read_csv(config.SAVED_DIR / "ch06-compare.csv"))
print(read_verdicts().query("chapter == 6").iloc[0]["verdict"])
