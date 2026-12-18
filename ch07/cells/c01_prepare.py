# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# 코랩에 없는 한글 글꼴 패키지와 6장 형태소 분석기를 설치한다.
# 사전학습 모델 도구(transformers)는 코랩에 이미 있어 설치하지 않는다
%pip install -q koreanize-matplotlib==0.1.1
%pip install -q kiwipiepy==0.25.1 kiwipiepy_model==0.25.0

sys.path.insert(0, os.path.join(REPO_DIR, "ch07"))
import review_kit
from review_kit.env import device_name

# 코랩이면 드라이브를 연결한다. 6장에서 받은 리뷰를 다시 쓴다
review_kit.mount_drive()
print("준비 완료: review_kit", review_kit.__version__)
# 미세 조정은 GPU가 있으면 빠르다(런타임 > 런타임 유형 변경)
print("장치:", device_name())
