"""책 전체에서 함께 쓰는 설정"""
from pathlib import Path

KIT_VERSION = "0.4.0"

# 모델 이름은 여기 한 곳에만 둔다
GEMINI_MODEL = "gemini-3.5-flash-lite"

# 보안 비밀·환경 변수 이름
KEY_NAME = "GEMINI_API_KEY"
# 예전 예제가 쓰던 이름. 이 이름은 읽지 않고 바꾸라고만 알린다
OLD_KEY_NAME = "GOOGLE_API_KEY"

# Gemini 응답을 기다리는 최대 시간(밀리초)
TIMEOUT_MS = 60_000

# 키 등급: "paid" 또는 "free". 코드가 알 수 없어 직접 적는다
# 저장 응답에 기록할 때만 쓴다(None이면 "unknown")
KEY_TIER = None

# 저장 응답 폴더(장 폴더 안의 saved/)
SAVED_DIR = Path(__file__).resolve().parent.parent / "saved"

# 드라이브 안에서 결과를 모아 둘 폴더 이름
DRIVE_FOLDER = "ml-review"

# 책 기준 버전: 코랩 기본 설치본(googlecolab/backend-info, 2026-12-09)
# 작가의 코랩 실행 결과로 확정 예정
# koreanize-matplotlib만 코랩에 없어 준비 셀에서 설치한다
BOOK_VERSIONS = {
    "python": "3.13.18",
    "numpy": "2.4.6",
    "pandas": "2.2.3",
    "matplotlib": "3.10.0",
    "scikit-learn": "1.6.1",
    "torch": "2.14.1",
    "google-genai": "2.34.0",
    "shap": "0.54.1",
    "koreanize-matplotlib": "0.1.1",
}

# 부 버전(가운데 숫자)만 달라도 결과가 바뀔 수 있어 경고하는 것
MINOR_STRICT = {"python", "scikit-learn"}

# 1장 쇼핑몰 방문 기록(UCI Online Shoppers, CC BY 4.0)
# CSV가 안 되면 같은 배포처의 zip을 받는다
DATA_URL = "https://archive.ics.uci.edu/static/public/468/data.csv"
DATA_ZIP_URL = ("https://archive.ics.uci.edu/static/public/468/"
                "online+shoppers+purchasing+intention+dataset.zip")
DATA_ZIP_MEMBER = "online_shoppers_intention.csv"
DOWNLOAD_TIMEOUT = 30  # 초

# 나누기·책이 만든 열에 쓰는 seed. 2장도 같은 값으로 다시 나눈다
SEED = 42

# 2장 가정 비용(원). 책이 정한 가정이고 실제 숫자는 고객사에 묻는다
# 안 살 사람에게 보낸 쿠폰 한 장의 비용
COUPON_COST = 5_000
# 살 사람을 놓쳐(쿠폰을 안 보내) 잃는 구매 한 건의 손해
MISSED_LOSS = 20_000

# 3장 LLM 분류. 공개 단가(달러, 100만 토큰당, 유료 Standard 등급)
# 확인일 2026-12-10, Gemini Developer API pricing. 출력에 사고 토큰 포함
PRICE_DATE = "2026-12-10"
PRICE_INPUT = 0.30
PRICE_OUTPUT = 2.50
# 저자이 받은 저장 응답의 키 등급
SAVED_TIER = "paid"
