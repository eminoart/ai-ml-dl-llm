# 코랩 제미나이 창에 붙여 넣을 프롬프트. 열 이름만 준다
columns = ", ".join(train.columns)
prompt = ("아래 열이 있는 표로 탐색적 데이터 분석을 해 주세요. "
          f"목표 열은 Revenue입니다.\n{columns}")
print(prompt)
