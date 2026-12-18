# c01_prepare
# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 받을 브랜치(main: 저장소의 최신 코드)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_BRANCH = "main"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
# 한글 글꼴과 오픈 합성 음성(Supertonic)만 설치한다. 받아쓰기 모델
# 도구(transformers)·소리 도구(librosa)는 코랩에 이미 있다.
# protobuf를 코랩 판으로 먼저 묶어 둔다(안 그러면 7.x로 올라감)
%pip install -q onnxruntime==1.32.0 protobuf==6.33.6
%pip install -q supertonic==1.3.1 koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch09"))
import review_kit
from review_kit.env import device_name

print("준비 완료: review_kit", review_kit.__version__)
# GPU가 있으면 받아쓰기가 빨라진다(없어도 저장 결과로 끝까지 감)
print("장치:", device_name())
