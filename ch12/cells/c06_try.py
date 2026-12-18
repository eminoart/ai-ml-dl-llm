# c06_try
# 고쳐 보기: READ를 내 길의 장으로 바꿔 보고서를 다시 만든다
if "rows" not in globals():
    raise RuntimeError("고쳐 보기는 c02 셀까지 먼저 실행하세요")

TRY_READ = [3, 8]  # 바꿔 보세요
mine_table = sm.summary_table(rows, TRY_READ, MINE)
path = sm.report_readme(mine_table, "report-try/README.md",
                        read=TRY_READ)
text = path.read_text(encoding="utf-8")
print(*[line for line in text.splitlines() if line.startswith("## ")],
      sep="\n")
show(mine_table[["의뢰(장)", "출처"]])
