# 점검 셀: 버전·장치·한글 그래프·Gemini·검수 모듈
from review_kit import KIT_VERSION, ask, check_env
from review_kit import korean_test_chart

check_env()
korean_test_chart()
answer = ask("머신러닝을 한 문장으로 설명해 주세요.",
             cache_key="ch00-hello")
print("Gemini:", answer)
print(f"검수 모듈 review_kit {KIT_VERSION} 불러오기 성공")
