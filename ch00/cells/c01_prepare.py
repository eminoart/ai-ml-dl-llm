# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# -q는 설치 메시지를 숨긴다. 이미 쓰던 패키지를 바꿔 깔 때는 빼고
# 재시작 안내가 뜨는지 본다
%pip install -q koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch00"))
import review_kit

print("준비 완료: review_kit", review_kit.__version__)
