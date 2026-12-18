# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# 코랩에 없는 한글 글꼴 패키지와 형태소 분석기를 설치한다
# 형태소 분석기 모델 패키지(약 90MB)는 받은 뒤 그 자리에서 설치
# 파일을 만들어 1분 안팎 걸릴 수 있다
%pip install -q koreanize-matplotlib==0.1.1
%pip install -q kiwipiepy==0.25.1 kiwipiepy_model==0.25.0

sys.path.insert(0, os.path.join(REPO_DIR, "ch06"))
import review_kit

# 코랩이면 드라이브를 연결한다. 받은 리뷰와 형태소 분석 결과를
# 드라이브에 남겨 다음 세션에서 다시 만들지 않는다(거부해도 진행)
review_kit.mount_drive()
print("준비 완료: review_kit", review_kit.__version__)
