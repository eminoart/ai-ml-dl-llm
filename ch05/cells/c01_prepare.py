# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# 코랩에 없는 한글 글꼴 패키지만 설치한다
# (torch·scipy·google-genai·Pillow는 코랩 기본 설치본을 쓴다)
%pip install -q koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch05"))
import review_kit

# 코랩이면 드라이브를 연결한다. 4장에서 드라이브에 남긴 데이터 캐시를
# 그대로 읽는다(없거나 거부하면 c02가 4장처럼 다시 받음)
review_kit.mount_drive()
print("준비 완료: review_kit", review_kit.__version__)
