# 준비 셀과 드라이브 연결 셀을 다시 실행한 뒤 읽는다
import pandas as pd
from review_kit import result_dir

path = result_dir("ch00") / "iris_counts.csv"
counts = pd.read_csv(path, index_col=0)["count"]
print(counts)
