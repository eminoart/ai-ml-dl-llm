# c02_summary
from review_kit import summary as sm
from review_kit import use_korean_font
from review_kit.compare import read_verdicts
from review_kit.report import show

use_korean_font()  # 그림의 한글이 보이게
# 3~11장이 남긴 판정 기록. 새로 재거나 부르지 않는다
verdicts = read_verdicts()
print(f"판정 기록 {len(verdicts)}줄 · 중간 판정(4·6장)은 뺌")
rows = sm.summary_rows(verdicts)
table = sm.summary_table(rows, READ, MINE)
print(f"종합 표 {len(table)}줄")
show(table[["의뢰(장)", "주 지표(단위)", "기준 방법", "데이터"]])
show(table[["의뢰(장)", "딥러닝", "LLM", "사람 대비", "고른 방법",
            "상태", "출처"]])
show(table[["의뢰(장)", "근거 숫자"]])
for task, again in zip(table["의뢰(장)"], table["다시 볼 조건"]):
    print(f"{task} 다시 볼 조건: {again}")  # 길어서 표 대신 줄로
print(table.attrs["small"])
print(sm.COLUMN_NOTE)
