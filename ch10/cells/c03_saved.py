# c03_saved
from review_kit.compare import read_verdicts

# 짧은 길: 저장 비교표와 판정(책이 실행한 결과)
show(pd.read_csv(config.SAVED_DIR / "ch10-compare.csv"))
part5 = read_verdicts().query("chapter == 10").iloc[0]
print(part5["verdict"])
print("면접 답변:", part5["interview"])
