# 6장. 불만 리뷰를 단어 빈도만으로 골라낼 수 있을까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch06/ch06.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch06.ipynb` — 코랩에서 여는 노트북
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 데이터와 모델

- **데이터**: bab2min(이민철)의 corpus 저장소 `sentiment/naver_shopping.txt`. 2020년 네이버 쇼핑에서 모은 리뷰 20만 줄이고, 한 줄은 `별점<TAB>글`입니다. 배포처가 불만(1~2점)과 아닌 쪽(4~5점)을 1:1에 가깝게 뽑았습니다.
- **이용 조건**: 저장소 루트 README의 라이선스 표기는 "Public Domain"이고 LICENSE 파일은 없습니다. 원 리뷰 글의 권리는 확인하지 못했습니다.
- **받는 방법**: `c02`가 커밋 `62f3097b6c6974cecda5571f2cd2b64aa3b7f01e`에 고정한 주소(`review_kit/config.py`의 `REVIEW_URL`)에서 약 20MB를 받고, sha256(`dc4d1aca0a14…`)이 책이 받은 파일과 같은지 확인합니다. 받은 파일과 형태소 분석 캐시는 `data/`(코랩은 드라이브 `ml-review/ch06/`)에 둡니다. 브랜치 이름(`master`) 주소는 쓰지 않습니다.
- **저장소에 없는 것**: 리뷰 파일, 형태소 분석 결과.
- **저장소에 있는 것**
  - `saved/ch06-compare.csv`: 3부 중간 비교표. 짧은 길(`c05`)이 읽습니다.
  - `saved/ch06-test-preds.csv.gz`: 테스트 세트의 행 번호·정답·예측·확률만 있고 리뷰 글은 없습니다. 7장이 읽습니다.
  - `saved/verdicts.jsonl`: 판정 기록.
- **출력에 나오는 리뷰**: 실제 리뷰는 `c12` 1건, `c13` 4건으로 모두 40자 이내의 짧은 글입니다. 숫자·영문·주소·전자우편을 `○`로 가리는 `mask`를 거칩니다. `배송이 빨라서 편안했어요` 같은 예문은 책이 만든 문장입니다.
- **형태소 분석기**: kiwipiepy 0.25.1·kiwipiepy_model 0.25.0(Apache-2.0). 준비 셀이 설치합니다.
- 이 장은 LLM을 부르지 않아 API 키와 GPU가 필요 없습니다.

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `ModuleNotFoundError: No module named 'kiwipiepy'` | 준비 셀(`c01`)을 건너뛰고 형태소 셀(`c07`)을 실행(새 세션) | 준비 셀부터 다시 실행 |
| `ValueError: sha256 다름: 받은 파일 6e928e436433…, 책 dc4d1aca0a14…. 받다가 깨졌을 수 있으니 …/naver_shopping.txt을 지우고 이 셀을 다시 실행하세요` | 받다가 끊겨 잘린 파일이 드라이브에 남음 | 그 파일을 지우고 `c02` 다시 실행 |
| `RuntimeError: 리뷰를 받지 못함: 인터넷 연결을 확인하고 … (HTTP Error 404: Not Found)` | 주소를 손으로 고치다 커밋 해시가 틀림(또는 연결 끊김) | `config.REVIEW_URL`을 책 값으로. 브랜치 이름(`master`) 주소는 쓰지 않는다 |
| `UserWarning: The parameter 'token_pattern' will not be used since 'tokenizer' is not None'` | `TfidfVectorizer(tokenizer=str.split)`만 주고 `token_pattern=None`을 뺌 | `token_pattern=None`을 함께 준다(`make_model`) |
| 형태소 글을 기본 `TfidfVectorizer()`에 넣으면 말이 `['ec', 'ef', 'va', 'vx', '어요']`만 남음 | 기본 자르기 규칙이 두 글자 이상 낱말만 남기고 소문자로 바꿔 '좋'·'않'·'지'가 사라지고 품사가 따로 떨어짐 | `tokenizer=str.split, token_pattern=None, lowercase=False` |
| `RuntimeError: 고쳐 보기는 c15 셀까지 먼저 실행하세요` | 짧은 길 뒤 `c16`만 실행 | 준비 셀부터 `c15`까지 실행한 뒤 `c16` |
