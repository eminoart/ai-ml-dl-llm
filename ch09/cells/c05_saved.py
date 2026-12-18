# c05_saved
from review_kit.compare import read_verdicts

# 짧은 길: 저장 비교표와 판정(책이 실행한 결과)
show(pd.read_csv(config.SAVED_DIR / "ch09-compare.csv"))
show(pd.read_csv(config.SAVED_DIR / "ch09-tts.csv"))
back9 = read_verdicts().query("chapter == 9").iloc[0]
print(back9["verdict"])
print("면접 답변:", back9["interview"])
