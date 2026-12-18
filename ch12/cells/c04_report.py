# c04_report
# 모델 선택 보고서 README 초안: 맨 위 종합 표, READ 장마다 절
path = sm.report_readme(table, "report/README.md", read=READ)
text = path.read_text(encoding="utf-8")
heads = [line for line in text.splitlines() if line.startswith("#")]
print(*heads, sep="\n")
sections = text.split("\n## ")[1:]  # 의뢰 절
if not sections:
    print("의뢰 절 없음: READ의 장 번호를 확인하세요")
else:
    first = sections[0].splitlines()
    print("---\n## " + first[0])
    for line in first:
        if line.startswith("**"):  # 칸 이름과 앞부분만
            print(line[:60])
