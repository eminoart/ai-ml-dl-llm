"""책 전체에서 함께 쓰는 설정"""
from pathlib import Path

KIT_VERSION = "0.12.0"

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
    "librosa": "0.11.0",  # 8장 소리 읽기·멜·MFCC(코랩 기본)
    "soundfile": "0.14.0",
    "supertonic": "1.3.1",  # 9장 오픈 TTS(준비 셀에서 설치)
    "onnxruntime": "1.32.0",
    "protobuf": "6.33.6",  # 코랩 기본. supertonic이 7.x로 올리지 않게
    "opencv-python-headless": "5.1.0.95",  # 10장 영상(코랩 기본)
    "bm25s": "0.3.17",  # 11장 키워드 검색(준비 셀에서 설치)
    "sentence-transformers": "5.7.0",  # 11장 벡터 검색(코랩 기본)
    "networkx": "3.7",  # 11장 지식그래프(코랩 기본)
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
BIN_ONLY = {SMALL_MODEL[0], BASE_MODEL[0]}  # 8장 AUDIO_MODEL도 더한다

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

# 8장 Speech Commands v0.02(Warden 2018, CC BY 4.0). 1초 영어 녹음
# 공식 주소(http)와 같은 파일을 https로 받는다(같은 ETag 확인)
SPEECH_URL = ("https://storage.googleapis.com/download.tensorflow.org/"
              "data/speech_commands_v0.02.tar.gz")
SPEECH_SHA256 = ("af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff7"
                 "91c709868ff58")
SPEECH_BYTES = 2_428_923_189  # 약 2.43GB(풀면 약 3.3GB)
SPEECH_FOLDER = "speech_commands_v0.02"  # data/ 아래 풀 폴더 이름
SPEECH_TIMEOUT = 60  # 초
SAMPLE_RATE = 16_000  # 녹음의 표본화율(1초 = 16,000개 숫자)

# 8장 알아들을 네 갈래(결정 151). '모르는 말'은 yes·no가 아닌 33단어,
# '무음'은 배경 잡음 파일에서 책이 자른 1초 조각
ARS_LABELS = ("yes", "no", "모르는 말", "무음")
# 채점에 쓰는 ARS 대답 비율(결정 152). 책이 정한 가정
ARS_RATIO = {"yes": 0.40, "no": 0.40, "모르는 말": 0.15, "무음": 0.05}
TRAIN_PER_LABEL = 1_000  # 학습: 공식 학습 몫에서 갈래마다
VALID_ROWS = 900  # 검증: 공식 검증 목록에서 ARS 비율로(yes가 397개뿐)
TEST_ROWS = 1_000  # 테스트: 공식 테스트 목록에서 ARS 비율로
# 무음 조각을 자르는 구간: 잡음 파일마다 앞 80%는 학습, 다음 10%는
# 검증, 마지막 10%는 테스트(겹친 조각이 세트를 넘지 않게)
NOISE_PARTS = {"학습": (0.0, 0.8), "검증": (0.8, 0.9),
               "테스트": (0.9, 1.0)}
# 그림에 쓰는 두 녹음(서로 다른 화자, 둘 다 1초 그대로)
PICTURE_CLIPS = ("yes/004ae714_nohash_0.wav", "no/012c8314_nohash_0.wav")

# 8장 가정 비용(원, 결정 153). 출처 없는 책의 가정
RIGHT_COST = 0  # 맞게 알아듣고 바로 처리
HANDOVER_COST = 500  # 상담원에게 넘김(무엇을 말했든 같음)
WRONG_COST = 5_000  # 잘못 알아듣고 처리(예를 아니요로 등)
# 거절 임곗값 후보: 가장 큰 확률(확신도)이 이보다 낮으면 넘긴다
REJECT_CUTS = tuple(round(i / 100, 2) for i in range(101))

# 8장 소리 특징(25ms 창, 10ms 간격 → 1초가 101칸)
N_FFT = 400
HOP = 160
PICTURE_MELS = 64  # 그림용 멜 스펙트로그램 칸 수
N_MFCC = 20  # MFCC 개수(+ 변화량, 평균·표준편차 → 80개)
MFCC_MELS = 40

# 8장 사전학습 오디오 모델(Apache-2.0, LibriSpeech로 사전학습).
# Speech Commands로 미세 조정된 공개 모델은 이 장 데이터로 이미
# 배웠을 수 있어 쓰지 않는다(7장 오염)
AUDIO_MODEL = ("facebook/wav2vec2-base",
               "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8")
BIN_ONLY.add(AUDIO_MODEL[0])
EMBED_BATCH = 16  # 한 번에 넣는 녹음 수

# 8장 LLM(오디오 입력). 검증 200건 × 1회, 테스트 1,000건 × 3회
AUDIO_LLM_VALID_ROWS = 200
AUDIO_LLM_RUNS = 3
AUDIO_CALL_LIMIT = 3_500  # 8장 전체 호출 상한(사전 확인 포함)
AUDIO_CALLS_BEFORE = 3  # 사전 확인(2026-12-13)에서 쓴 호출
# 공식 문서의 오디오 토큰 환산(Audio understanding, 2026-12-13 확인)
DOC_AUDIO_TOKENS = 32  # 1초당
# 오디오 입력 단가는 글과 같다(gemini-3.5-flash-lite, 2026-12-13 확인)
AUDIO_PRICE_DATE = "2026-12-13"
ARS_DAILY = 10_000  # 하루 ARS 대답 수(가정, 한 달 요금 계산용)

# 9장 공개 음성: Zeroth-Korean(OpenSLR 40, Lucas Jo·Wonkyum Lee,
# CC BY 4.0) 테스트 분할만. Hugging Face 미러 kresnik/zeroth_korean의
# Parquet 파일 하나(457발화·10명·약 1.2시간)를 커밋 고정으로 받는다
ZEROTH_REPO = "kresnik/zeroth_korean"
ZEROTH_REVISION = "1fe937899f828af822293d05e086200946088bdf"
ZEROTH_FILE = "data/test-00000-of-00001.parquet"
ZEROTH_SHA256 = ("2f6382b902622ede1bf35e5a167a9b06b0f1b8c896e1947324b8b5"
                 "180fca7502")
ZEROTH_BYTES = 59_847_930  # 약 60MB
SPEAKER_PARTS = 5  # 화자 10명을 번호 순서로 2명씩 5조각(흔들림 범위)

# 9장 받아쓰기 모델(MIT). 같은 계열에서 크기만 다른 두 모델
STT_MODELS = {
    "whisper-tiny": ("openai/whisper-tiny",
                     "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"),
    "whisper-small": ("openai/whisper-small",
                      "973afd24965f72e36ca33b3055d56a652f456b4d"),
}
STT_BASE = "whisper-tiny"  # 4부 뒤쪽 기준(가장 작은 모델)
WHISPER_OPTIONS = {"language": "korean", "task": "transcribe"}
# 정규화 단계: 그대로 / 공백·문장부호 지움 / + 숫자를 한글로 읽기
CER_LEVELS = ("raw", "basic", "number")
CER_MAIN = "basic"  # 판정에 쓰는 '정규화 후'
CLOSE_FLOOR = 0.5  # 아슬아슬 문턱의 바닥(%p)

# 9장 LLM 받아쓰기: 457발화 × 3회(결정 145 짝지은 부트스트랩)
STT_LLM_RUNS = 3
SPEECH_CALL_LIMIT = 1_800  # 9장 호출 상한(8장과 따로 셈)
SPEECH_CALLS_BEFORE = 2  # 사전 확인(2026-12-14)에서 쓴 호출

# 9장 합성 음성(TTS). 오픈 모델은 패키지가 모델 커밋을 고정한다
SUPERTONIC_MODEL = "supertonic-3"  # Supertone/supertonic-3@724fb5a
SUPERTONIC_VOICE = "F1"  # OpenRAIL-M: 기계 생성임을 밝히고 쓴다
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Kore"  # 미리 만든 목소리 30개 중 하나
LISTEN_PASS = 4.0  # 청취 두 점수 평균이 모두 이 점수 이상이면 들려줄 만함
# Gemini TTS 단가(달러, 100만 토큰당, 2026-12-13 확인). 출력은 오디오
# 1초 약 25토큰. 2027-01-01부터 두 배
TTS_PRICE_DATE = "2026-12-13"
TTS_PRICES = {"2026": {"input": 0.50, "output": 9.00},
              "2027-01-01부터": {"input": 1.00, "output": 18.00}}
# ARS 안내 6문장(대본 초안 01~04·25·26, 책이 만든 가상 문장)
ARS_LINES = {
    "01": "안녕하세요, 누리바람 고객센터입니다.",
    "02": "주문 조회는 1번, 배송 문의는 2번, 상담원 연결은 0번을 눌러 "
          "주세요.",
    "03": "지금은 상담 대기 시간이 약 3분입니다.",
    "04": "통화 품질 향상을 위해 상담 내용이 녹음됩니다.",
    "25": "상담이 종료되었습니다. 만족도 조사를 위해 잠시 기다려 주세요.",
    "26": "상담원이 친절했다면 5번, 보통이면 3번, 불친절했다면 1번을 "
          "눌러 주세요.",
}
# 작가 녹음의 틀리면 안 되는 칸(대본 번호: 칸 글자). 녹음이 오면 쓴다
SCRIPT_FIELDS = {"08": "010-0472-3815", "09": "NB20261208",
                 "11": "289,000원", "22": "15,900원",
                 "24": "NB20261212"}

# 9장 비용 환산(책의 가정, 출처 없음): 하루 통화 1,000건 × 평균 3분
CALLS_PER_DAY = 1_000
CALL_MINUTES = 3

# 10장 합성 창고 영상(결정 166). 책의 코드가 만든 영상이라 정답 구간을
# 코드가 안다. 위에서 내려다본 고정 카메라 한 대, 바닥·선반은 늘 같고
# 영상마다 상자 배치·사람 움직임·조명이 다르다(seed)
VIDEO_SIZE = (320, 240)  # 가로·세로(픽셀)
VIDEO_FPS = 10  # 원래 영상의 초당 프레임
VIDEO_CODEC = "mp4v"  # OpenCV pip 판이 바로 쓰는 MPEG-4 코덱
FORKLIFT_LENGTH = 40  # 지게차 한 대 길이(픽셀, 포크 포함)
# 정답 거리 문턱(픽셀): 지게차와 사람 사이가 이만큼 이하면 '근접'.
# 정의 글의 '한 대 길이'(A)와 사람마다 넓게 보는 '한 대 반'(B)
NEAR_GAPS = {"A": 40, "B": 60}
NEAR_MAIN = "A"  # 판정 숫자는 A, 흔들림 범위는 A·B
DROP_SECONDS = 0.5  # 상자가 떨어지는 시간(1초 미만 짧은 사건)
# 영상마다 각본: (초, 일). 근접·사이·멀리 = 사람이 통로를 건넘
# (지게차와 가장 가까울 때 약 5·50픽셀, 멀리는 될 수 있는 한 멀리),
# 떨어짐 = 선반 상자가 떨어짐, 반사·그림자·어두움 = 조명 변화
VIDEOS = {
    "ex1": {"role": "예시", "seed": 11, "seconds": 40, "phase": 0.0,
            "script": [(5, "근접"), (11, "멀리"), (15.4, "떨어짐"),
                       (20, "근접"), (24, "반사"), (30, "사이"),
                       (35, "근접")]},
    "ex2": {"role": "예시", "seed": 12, "seconds": 40, "phase": 5.0,
            "script": [(6, "근접"), (10, "그림자"), (16, "근접"),
                       (22, "멀리"), (26, "어두움"), (31, "근접"),
                       (36, "사이")]},
    "t1": {"role": "채점", "seed": 21, "seconds": 50, "phase": 2.0,
           "script": [(5, "근접"), (11, "멀리"), (17, "사이"),
                      (21, "반사"), (27, "근접"), (34, "근접"),
                      (40, "멀리"), (45, "근접")]},
    "t2": {"role": "채점", "seed": 22, "seconds": 50, "phase": 7.0,
           "script": [(4, "근접"), (9.3, "떨어짐"), (13, "멀리"),
                      (19, "근접"), (24, "그림자"), (30, "사이"),
                      (36, "근접"), (41.6, "떨어짐"), (46, "근접")]},
    "t3": {"role": "채점", "seed": 23, "seconds": 50, "phase": 11.0,
           "script": [(5, "사이"), (11, "근접"), (15, "어두움"),
                      (21, "근접"), (27, "멀리"), (31.7, "떨어짐"),
                      (37, "근접"), (42, "반사"), (47, "근접")]},
    "t4": {"role": "채점", "seed": 24, "seconds": 50, "phase": 4.0,
           "script": [(6, "근접"), (10, "반사"), (15, "근접"),
                      (20, "멀리"), (25, "그림자"), (31, "근접"),
                      (37, "사이"), (44, "근접")]},
    "t5": {"role": "채점", "seed": 25, "seconds": 50, "phase": 9.0,
           "script": [(5, "멀리"), (10, "근접"), (14, "어두움"),
                      (19, "사이"), (25, "근접"), (31, "근접"),
                      (36, "멀리"), (42, "근접"), (46, "그림자")]},
}
# 짧은 사건(떨어짐)이 든 채점 영상: 제미나이 fps를 높여 한 번 더 본다
SHORT_EVENT_VIDEOS = ("t2", "t3")

# 10장 채점(결정 164, E13): 1초 이상 겹치거나 시작이 2초 안이면 찾음
MATCH_OVERLAP = 1.0  # 초
MATCH_TOL = 2.0  # 초
MERGE_GAP = 1.0  # 이 초 안으로 끊긴 구간은 하나로 잇는다
# 사람은 알림 하나마다 앞뒤를 함께 본다(결정 E41): 다시 볼 구간은
# 알림 구간을 앞뒤로 찾음 허용 오차만큼 넓혀 합친 길이
REVIEW_PAD = MATCH_TOL  # 초
# 가정 비용(원, 출처 없는 책의 가정, 결정 E37): 놓친 위험 장면 1건,
# 사람이 영상 1시간을 보는 값(기준선 '전부 봄'과 같다). AI가 올린
# 구간만 사람이 다시 본다 → 헛경보는 다시 볼 시간으로 비용에 든다
MISS_COST = 50_000
REVIEW_HOUR_COST = 60_000

# 10장 움직임 규칙·임베딩 찾기
MOTION_WIDTH = 160  # 차이를 잴 때 줄이는 가로 픽셀
# 밝기 차이가 잡음 문턱 이하인 화소는 카메라·압축 잡음으로 보고 0으로
# 둔다(결정 E40). 잡음을 거르지 않으면 mp4 키프레임(12장마다)에서
# 잡음 모양이 한꺼번에 바뀌어 1.2초 간격 톱니가 생긴다. 문턱은 이
# 후보 가운데 예시 영상에서 고른다(결정 167, video.pick_noise)
MOTION_NOISES = (4, 6, 8, 10)
MIN_EVENT_SECONDS = 2.0  # 움직임 규칙: 이보다 짧은 구간은 버림(E7)
EMBED_EVERY = 1.0  # 임베딩은 1초에 한 장

# 10장 제미나이 영상 입력(결정 166 E10·E12)
VIDEO_LLM_RUNS = 3
VIDEO_FPS_HIGH = 5  # 짧은 사건 영상만 이 fps로 한 번 더
VIDEO_CALL_LIMIT = 150  # 10장 호출 상한(8·9장과 따로 셈)
VIDEO_CALLS_BEFORE = 2  # 사전 확인(2026-12-15)에서 쓴 호출
VIDEO_PRICE_DATE = "2026-12-15"  # 입력 $0.30(영상 같음)·출력 $2.50
DOC_VIDEO_TOKENS = 100  # 문서: 기본(낮은) 해상도에서 영상 1초 약 100토큰

# 10장 한 달 환산(책의 가정, 출처 없음): 카메라 10대 × 하루 10시간
CAMERAS = 10
CAMERA_HOURS = 10
MONTH_DAYS = 30

# 11장 사내 문서 검색(결정 169~174). 책이 만든 가상 생활가전 회사
# '솔바람가전'의 문서 40개와 질문 100개(data/)
DOCS_FOLDER = Path(__file__).resolve().parent.parent / "data"
PASSAGE_MAX = 400  # 문단이 이보다 길면 문장 경계에서 자른다(글자)
TOP_K = 5  # 모든 검색 방법이 답 프롬프트에 넣는 문단 수(E13)
# 질문 유형(E5). 채점 80 = 24·24·12·8·12, 예시 20 = 6·6·3·2·3
QUESTION_TYPES = ("단일 홉", "다중 홉", "비교", "전체", "답 없음")
ITEMS_NEEDED = 2  # '전체' 질문: 핵심 항목 3개 중 이만큼 있으면 맞음
ANSWER_MAX = 120  # 답이 이보다 길면(정규화 뒤 글자) 늘어놓기로 보고 오답
# 이런 말이 든 답은 '모름'으로 센다(띄어쓰기를 지운 뒤 비교)
UNKNOWN_WORDS = ("모름", "모릅니다", "알수없", "문서에없", "찾을수없")

# 11장 1,000문항당 가정 비용(원, 결정 172·E41). 출처 없는 책의 가정.
# 10장 사람 시간 단가 60,000원/시간과 같은 값(10분 = 10,000원)
FIND_COST = 10_000  # '모름' 한 건: 사람이 직접 10분 찾는다
BAD_ANSWER_COST = 50_000  # 오답 한 건: 틀린 규정으로 처리한 뒤 되돌림
CHECK_COST = 1_000  # 답한 한 건: 사람이 근거를 1분 확인(맞든 틀리든)
HUMAN_BASELINE = 1_000 * FIND_COST  # 사람이 전부 찾기 = 1,000만 원
COST_RULE_DATE = "2026-12-15"  # 식·채점 코드를 정한 날(방법 실행 전)
BOOT_ROUNDS = 5_000  # 짝지은 층별 부트스트랩 횟수(seed는 SEED)

# 11장 검색 방법(2단계). 아래 값은 예시 20문항과 문서만 보고 정했고
# 채점 80문항을 돌리기 전에 고정했다(E7·E45)
# 벡터 검색 모델(MIT). 리비전을 박아 같은 가중치를 받는다
E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
GRAPH_HOPS = 2  # 그래프 검색: 질문 속 개체에서 이만큼 건너간 이웃까지
TODAY_TEXT = "2026년 12월 15일"  # 답 프롬프트의 '오늘'(지금 판 규정)

# 11장 제미나이 호출(E21·E46): 추출 3회, 답 3회, 상한은 재시도 포함
RAG_RUNS = 3
RAG_CALL_LIMIT = 2_500
RAG_PRICE_DATE = "2026-12-15"  # 단가 확인일(입력 $0.30·출력 $2.50)
# 인덱싱 비용 환산(책의 가정, 출처 없음): 문서가 바뀌어 한 달에 한 번
# 그래프를 다시 만들고, 한 달에 질문이 이만큼 들어온다(E10)
MONTH_QUESTIONS = 3_000
