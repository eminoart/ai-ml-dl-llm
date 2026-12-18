# c01_prepare
# 준비 셀: 세션이 새로 시작되면 이 셀부터 다시 실행한다
import os
import sys

# 예제 저장소 주소와 책에 맞춘 태그(태그 이름은 출간 때 확정)
REPO_URL = "https://github.com/eminoart/ai-ml-dl-llm.git"
REPO_TAG = "v1.0"
REPO_DIR = "/content/ml-review"

if not os.path.exists(REPO_DIR):  # 이미 받았으면 건너뛴다
    !git clone -q --depth 1 --branch {REPO_TAG} {REPO_URL} {REPO_DIR}
%pip install -q koreanize-matplotlib==0.1.1

sys.path.insert(0, os.path.join(REPO_DIR, "ch12"))
import review_kit

# 읽은 장 번호. None이면 전부, 예: READ = [3, 7]
READ = None
# 내가 돌린 판정 기록. None이면 책 저장본만 쓴다.
# 각 장 판정 셀은 세션 디스크(/content/ml-review/chNN/saved/
# verdicts.jsonl)에 써서 세션이 끝나면 사라진다. 그 장을 돌린
# 세션에서 드라이브로 복사해 둔 경로를 적는다. 예:
# MINE = "/content/drive/MyDrive/ml-review/ch03/verdicts.jsonl"
MINE = None
if MINE:
    review_kit.mount_drive()
print("준비 완료: review_kit", review_kit.__version__)
