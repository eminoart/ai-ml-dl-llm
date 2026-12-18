# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 책에 맞춘 태그(태그 이름은 출간 때 확정)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_TAG = "v1.0"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_TAG} {REPO_URL} {REPO_DIR}
# 코랩에 없는 한글 글꼴 패키지만 설치한다(torch·shap은 코랩 기본)
%pip install -q koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch03"))
import review_kit

print("준비 완료: review_kit", review_kit.__version__)
