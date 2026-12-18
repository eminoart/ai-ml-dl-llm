# 9장. 받아쓰기에 큰 모델이 필요한가, 합성 음성은 들려줘도 될까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/v1.0/ch09/ch09.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch09.ipynb` — 코랩에서 여는 노트북
- `make_llm_saved.py` — 제미나이 저장 응답을 직접 다시 만드는 스크립트(선택, 키 필요)
- `make_saved.py` — 저장 결과를 다시 만드는 스크립트(선택)
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 데이터와 모델

- **공개 음성**: Zeroth-Korean(OpenSLR 40, Lucas Jo·Wonkyum Lee, https://www.openslr.org/40/), **CC BY 4.0**(https://creativecommons.org/licenses/by/4.0/). 테스트 분할 457발화·화자 10명·71분. 스마트폰 앱으로 모은 낭독이라 전화 통화와 다릅니다.
  - **바꾼 점**: 테스트 분할만 씀, 정답 글을 `saved/ch09-utts.csv`로 옮김.
  - `c06`이 Hugging Face 미러 `kresnik/zeroth_korean`@`1fe9378`의 Parquet 파일 하나(약 60MB)를 받아 sha256을 확인합니다.
- **받아쓰기 모델**: `openai/whisper-tiny`@`169d4a4`·`openai/whisper-small`@`973afd2`(OpenAI whisper 저장소 표기 MIT, `c08`이 받음), 제미나이 `gemini-3.5-flash-lite`(저장 응답, 457발화 × 3회).
- **합성 음성 모델**: Supertonic 3(`supertonic==1.3.1`, 모델 `Supertone/supertonic-3`@`724fb5a`, OpenRAIL-M: 기계 생성임을 밝히고 사칭 금지, `c13`이 약 404MB를 받음), 제미나이 TTS `gemini-3.8-flash-tts`(목소리 `Kore`, 저장 음성).
- **저장소에 없는 것**: Parquet·음성 원본·모델 가중치.
- **저장소에 있는 것**
  - `saved/ch09-utts.csv`: 457발화의 id·화자·길이·정답 글(CC BY 4.0). 음성은 없습니다.
  - `saved/ch09-stt/whisper-tiny.csv`·`whisper-small.csv`: 받아쓴 글과 걸린 초. `c08`의 `USE_SAVED = True`면 읽습니다.
  - `saved/llm/ch09-stt.jsonl`(1,371줄)·`ch09-loop.jsonl`(12줄)·`ch09-calls.json`: 제미나이 받아쓰기 저장 응답(보낸 WAV의 sha256 포함, 소리·키 없음)과 호출 수.
  - `saved/ch09-tts/`: **AI 합성 음성** FLAC 12개(책이 만든 가상 ARS 문장)와 합성 기록·되돌려 받아쓰기 결과.
  - `saved/ch09-script.csv`(콜센터 대본 26문장), `saved/ch09-compare.csv`·`ch09-tts.csv`(4부 뒤쪽 비교표), `saved/verdicts.jsonl`(판정 기록).
- 저자 녹음과 청취 평가는 아직 없어 표에 '대기'로 나옵니다.

## 판정 단계

지표는 정규화(띄어쓰기·문장부호 지움) 뒤 글자 오류율(CER)이고 낮을수록 좋습니다. 4부 뒤쪽 기준은 whisper-tiny입니다. 판정은 노트북의 15단계와 16단계가 냅니다.

**15단계(`c15`): 비교표와 다시 뽑기**
- 받아쓰기 비교표: CER(정규화 전·후), 흔들림 범위, 숫자 칸 맞힘, 1분당 처리 시간, 돈.
- 흔들림 범위(`part_cers`): 457발화를 화자 2명씩 5조각으로 나눠 잰 CER의 최소~최대.
- 짝지은 부트스트랩(`bootstrap_cer`): 같은 457발화를 두 방법에 함께 5,000번 다시 뽑아(seed 42) CER 차이의 95% 구간을 잽니다. whisper-small − tiny −14.36~−9.97%p, 제미나이 − tiny −17.30~−12.81%p, 제미나이 − small −3.54~−2.38%p(셋 다 0 밖).
- 합성 음성 비교표: 되돌려 받아쓰기 CER, 청취 칸, 1문장 합성 시간, 요금, 라이선스 조건.

**16단계(`c16`): 판정 문장과 기록**
- 받아쓰기: 범위가 겹치지 않을 때만 이긴다고 씁니다. 범위가 갈려도 부트스트랩 구간이 0을 품으면 '흔들림 안'입니다(`judge_cer`). 제미나이는 small과 범위가 겹치지 않고 구간도 0 밖이라 '범위를 넘어 낮음'입니다.
- 숫자 칸: 제미나이 세 회차 80~82/85, whisper-small 81/85가 그 범위 안이라 숫자 칸으로는 두 방법을 가르지 않습니다.
- 합성 음성: 되돌려 받아쓰기 CER(Supertonic 3 0.7%, 제미나이 TTS 2.2%)만 적고, 들려줘도 되는지는 청취 평가 뒤 정합니다. 청취 점수가 들어오면 모델마다 자연스러움·알아듣기 평균이 모두 4점 이상일 때 '들려줄 만함', 아니면 '고쳐서 다시'입니다.
- 판정·면접 답변·가정을 `saved/verdicts.jsonl` 7줄째에 씁니다(다시 실행하면 7줄째를 덮어씀).
