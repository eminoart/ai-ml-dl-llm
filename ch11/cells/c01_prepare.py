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
# 한글 글꼴, 키워드 검색(bm25s), 6장 형태소 분석기를 설치한다.
# 벡터 검색(sentence-transformers)·그래프(networkx)는 코랩에 있다
%pip install -q koreanize-matplotlib==0.1.1 bm25s==0.3.17
%pip install -q kiwipiepy==0.25.1 kiwipiepy_model==0.25.0

sys.path.insert(0, os.path.join(REPO_DIR, "ch11"))
import review_kit

print("준비 완료: review_kit", review_kit.__version__)
