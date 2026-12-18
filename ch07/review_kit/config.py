"""책 전체에서 함께 쓰는 설정"""
from pathlib import Path

KIT_VERSION = "0.8.0"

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
    "torchvision": "0.29.1",
    "koreanize-matplotlib": "0.1.1",
    "pillow": "13.0.0",  # 5장 웨이퍼 맵 PNG
    "kiwipiepy": "0.25.1",  # 6장 형태소 분석(준비 셀에서 설치)
    "kiwipiepy_model": "0.25.0",
    "transformers": "5.24.1",  # 7장 사전학습 언어 모델(코랩 기본)
    "tokenizers": "0.23.3",
    "huggingface_hub": "1.33.0",
    "safetensors": "0.8.0",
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
# Gemini Developer API pricing. 출력에 사고 토큰 포함
# 확인일: 3장 2026-12-10 확인, 5장 2026-12-11 재확인(값 같음)
PRICE_DATE = "2026-12-11"
PRICE_INPUT = 0.30
PRICE_OUTPUT = 2.50
# 저자이 받은 저장 응답의 키 등급
SAVED_TIER = "paid"

# 4장 웨이퍼 맵(MIR-WM811K, Copyright 2015 Jyh-Shing Roger Jang)
# 원 배포처 zip. https는 서버가 연결을 끊어 http만 된다
WAFER_URL = "http://mirlab.org/dataSet/public/MIR-WM811K.zip"
# 공식 체크섬이 없어 책이 2026-12-10에 받은 파일의 값을 적는다
WAFER_SHA256 = ("81431a81ceac0e96caef08f50aaecc4970edc56e7df7703ee"
                "17fb9e321853eef")
WAFER_FOLDER = "MIR-WM811K/Python/"  # zip에서 이 폴더만 푼다
WAFER_PICKLE = WAFER_FOLDER + "WM811K.pkl"
WAFER_TIMEOUT = 60  # 초. 받는 중 이만큼 응답이 없으면 멈춘다
WAFER_SIZE = 32  # 맵을 줄일 가로·세로 칸 수
# 정상(none)이 0번, 결함 8종이 1~8번
WAFER_CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
                 "Loc", "Random", "Scratch", "Near-full"]

# 5장 웨이퍼 맵 이미지 분류(Gemini 멀티모달)
WAFER_PX = 256  # 32×32 맵을 가장 가까운 칸으로 키운 PNG 크기
# 이미지 해상도(media_resolution). None이면 API 기본값
# (5장 사전 확인: 기본값 이미지 한 장 1,089토큰, 2026-12-11 실측)
WAFER_RESOLUTION = None
# 5장 저장 응답을 만드는 호출 상한(결정 E4)
WAFER_CALL_LIMIT = 1_000

# 6장 네이버 쇼핑 리뷰(bab2min/corpus, 저장소 README 표기 Public Domain)
# 커밋을 박은 주소라 브랜치가 바뀌어도 같은 파일을 받는다
REVIEW_COMMIT = "62f3097b6c6974cecda5571f2cd2b64aa3b7f01e"
REVIEW_URL = ("https://raw.githubusercontent.com/bab2min/corpus/"
              f"{REVIEW_COMMIT}/sentiment/naver_shopping.txt")
# 공식 체크섬이 없어 책이 2026-12-12에 받은 파일의 값을 적는다
REVIEW_SHA256 = ("dc4d1aca0a148671cbe80bcb81962eee297370acab42be93c1"
                 "617ce9336479c0")
REVIEW_TIMEOUT = 60  # 초
# 별점 1~2점은 불만, 4~5점은 불만 아님(배포처 기준, 3점은 쓰지 않음)
COMPLAINT_STARS = (1, 2)

# 6장 가정 비용(원). 책이 정한 가정이고 실제 숫자는 고객사에 묻는다
# 불만이 아닌데 올린 리뷰 한 건을 담당자가 읽고 넘기는 비용
REVIEW_COST = 1_000
# 불만 리뷰를 놓쳐 대응하지 못한 한 건의 손해
MISSED_COMPLAINT = 5_000

# 6장 0번 기준선 단어 목록(책이 고름, 결정 137)
# 학습 세트에서 별점 쪽마다 자주 나온 띄어쓰기 단위 상위 300개를 보고
# 평가·감정을 나타내는 말의 줄기만 쪽마다 20개 골랐다(ㅠ·ㅎ 같은
# 글자는 넣지 않음). 테스트 세트는 보지 않았다
LEXICON = {
    "불만": ["별로", "아쉽", "실망", "반품", "교환", "냄새", "귀찮",
           "느리", "불편", "얇", "깨지", "비추", "그닥", "전혀",
           "절대", "안", "못", "않", "없", "아니"],
    "아님": ["좋", "만족", "최고", "감사", "빠르", "맛있", "예쁘",
           "이쁘", "튼튼", "깔끔", "편하", "저렴", "가성비", "추천",
           "굿", "가볍", "부드럽", "귀엽", "신선", "시원"],
}

# 7장 사전학습 언어 모델(Hugging Face). (이름, 커밋 해시)
# 커밋을 박아 두면 모델 저장소가 바뀌어도 같은 파일을 받는다
# KoELECTRA-small v3: 저장소 LICENSE Apache-2.0(HF 카드에는 표기 없음)
SMALL_MODEL = ("monologg/koelectra-small-v3-discriminator",
               "7488f8db0f208beff4a1f3f9bb3ed04650a89ed7")
# KcELECTRA-base v2022: MIT. 참고 줄(seed 하나)
BASE_MODEL = ("beomi/KcELECTRA-base-v2022",
              "87285578b4686b6d190abd40e947a2a416add6de")
# 오염 점검용 공개 모델(MIT). 카드가 이 책과 같은 리뷰 파일로
# 별점 1·2·4·5 네 갈래를 학습했다고 밝힌다
PUBLIC_MODEL = ("cringepnh/koelectra-korean-shopping-rating",
                "39c9e1d733a0de2c4728dc023d7badf1a3c23980")
# 그 커밋에 pytorch_model.bin만 있는 모델. 이 파일만 받는다
# (자동 변환본 safetensors는 고정 커밋 밖에 있어 받지 않는다. load_plm이
# DISABLE_SAFETENSORS_CONVERSION=1을 켬). 받는 양 small 약 57MB
BIN_ONLY = {SMALL_MODEL[0], BASE_MODEL[0]}

# 7장 미세 조정 설정(결정 139)
FT_ROWS = 20_000  # 학습 세트에서 층화로 뽑는 리뷰 수
FT_VALID_ROWS = 5_000  # 에폭·임곗값을 고를 검증 세트 표본
FT_EPOCHS = 2
FT_RATE = 5e-5  # AdamW 학습률(small)
BASE_RATE = 2e-5  # base 참고 줄 학습률
FT_SEEDS = (42, 43, 44)  # 흔들림 범위를 잴 seed 세 개
WRONG_RATE = 1e-2  # 틀린 장면: 너무 큰 학습률
WRONG_ROWS = 2_000  # 틀린 장면에서 배우는 리뷰 수(1에폭)
CONTAM_ROWS = 2_000  # 책이 만든 오염: 학습에 섞을 테스트 리뷰 수
# 미세 조정한 모델에 넣어 볼 책이 만든 예문(6장 순서 예문 두 개)
PROBE_TEXTS = ("가격은 별로인데 맛은 좋아요", "맛은 별로인데 가격은 좋아요")

# 7장 LLM 리뷰 분류(결정 141·143)
LLM_VALID_ROWS = 200  # zero/few-shot을 고를 검증 표본
LLM_TEST_ROWS = 1_000  # 테스트 층화 표본
LLM_RUNS = 3  # 같은 표본을 묻는 횟수
HARD_ROWS = 150  # 어려운 리뷰(호출 상한 안에 들게 200 → 150)
# 7장 전체 호출 상한(사전 확인 2번 포함). 넘을 것 같으면 멈춘다
LLM_CALL_LIMIT = 4_000
LLM_CALLS_BEFORE = 2  # 사전 확인(2026-12-12)에서 쓴 호출

# 7장 API 단가(달러, 100만 토큰당). Gemini Developer API pricing,
# gemini-3.5-flash-lite. 출력에 사고 토큰 포함. Batch는 절반.
# 사고 수준은 지정하지 않아 모델 기본값(classify.call_json 주석)
API_PRICE_DATE = "2026-12-12"
API_PRICES = {"표준": {"input": 0.30, "output": 2.50},
              "Batch": {"input": 0.15, "output": 1.25}}
# 원 환산 환율: 한국은행 경제통계시스템(ECOS) 731Y001
# '원/미국달러(매매기준율)' 2026-12-11 값(2026-12-12 확인)
WON_PER_DOLLAR = 1_319.6
RATE_DATE = "2026-12-11"
