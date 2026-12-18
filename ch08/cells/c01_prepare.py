# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# 코랩에 없는 한글 글꼴 패키지만 설치한다. 소리 도구(librosa)와
# 사전학습 모델 도구(transformers)는 코랩에 이미 있다
%pip install -q koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch08"))
import review_kit
from review_kit.env import device_name

print("준비 완료: review_kit", review_kit.__version__)
# GPU가 없어도 된다(사전학습 모델은 녹음 5,900개를 CPU로 몇 분)
print("장치:", device_name())
