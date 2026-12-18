# 5장. 새 불량은 LLM에게 그림만 보여 주면 될까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/v1.0/ch05/ch05.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch05.ipynb` — 코랩에서 여는 노트북
- `make_llm_saved.py` — 제미나이 저장 응답을 직접 다시 만드는 스크립트(선택, 키 필요)
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 데이터와 모델

- **데이터**: 4장과 같은 MIR-WM811K입니다. 저작권 표시·이용 조건·두 인용은 `ch04/README.md`의 '데이터와 모델'에 있습니다. 원 데이터와 캐시는 저장소에 없습니다. 4장에서 드라이브에 캐시를 남겼으면 `c02`가 캐시만 읽고, 없으면 4장처럼 원 배포처에서 받아 sha256을 확인합니다.
- **4장 모델**: 손 특징 모델은 `c03`이 4장과 같은 seed·분할로 다시 배웁니다. 작은 CNN은 4장 저장 가중치 `saved/ch04-cnn/inverse-42·43·44.pt`를 읽습니다.
- **LLM**: `gemini-3.5-flash-lite`. 보내는 것은 공개 WM-811K 맵 그림(256×256 PNG)과 고정 프롬프트뿐입니다.
- **저장 응답**: `saved/llm/ch05-valid.jsonl`(180줄)·`ch05-test.jsonl`(760줄), 2026-12-11에 만들었고 이미지 해상도는 기본값입니다. 한 줄에 맵 id·방식·회차·답·이유·토큰·호출 시간·보낸 내용 지문이 있고, 키나 개인 정보는 없습니다. 키가 없어도 노트북은 이 파일로 끝까지 실행됩니다.
- 그 밖에 `saved/ch05-compare.csv`(2부 최종 비교표), `saved/verdicts.jsonl`(판정 기록)이 있습니다.

## 저장 응답을 직접 만들기(`make_llm_saved.py`)

책의 저장 응답을 내 키로 다시 만들 때 씁니다. 노트북을 따라 하는 데는 필요 없습니다.

- 코랩 밖 파이썬 환경에서 `ch05/` 폴더 안에서 실행합니다. 4장 캐시(`wm811k-32.npz`)가 든 폴더를 `WAFER_DIR`로 알려 줍니다(없으면 `./data`).
- 키는 환경 변수 `GEMINI_API_KEY`로만 넘깁니다. 코드·노트북·명령 줄에 키 값을 적지 않습니다.

```console
$ cd ch05
$ read -s GEMINI_API_KEY && export GEMINI_API_KEY
$ export WAFER_DIR=[4장 캐시가 든 폴더]
$ python make_llm_saved.py valid
$ python make_llm_saved.py test
$ python make_llm_saved.py extra
```

- `valid`: 검증 90장 × zero-shot·few-shot. `test`: `valid`에서 고른 방식으로 테스트 220장 × 3회. `extra`: 예시 순서를 거꾸로 한 40장, 다른 방식 1회(Donut 40장·Scratch 20장). 이 순서로 실행합니다.
- **이어받기**: 이미 저장된 (맵, 방식, 회차)는 건너뛰고 없는 것만 물어 `saved/llm/`에 한 줄씩 더합니다. 중간에 끊기거나 한도에 걸려 멈추면 같은 명령을 다시 실행하면 이어 갑니다. 무료 등급이면 하루 한도에 따라 며칠에 나눠 돌릴 수 있습니다.
- 저장소에 든 책의 응답이 그대로 있으면 물을 것이 없어 바로 끝납니다. 처음부터 만들려면 `saved/llm/ch05-*.jsonl`을 다른 폴더로 옮긴 뒤 실행합니다.
- **다시 묻기**: 한도 초과(429)·서버 오류(5xx)·응답 지연이면 60초 쉬고 다시 묻습니다(최대 5번). 그래도 이어지면 받은 응답을 저장해 둔 채 멈춥니다.
- **호출 한도**: 지금까지 보낸 횟수에 이번에 물을 건수를 더해 1,000(`config.WAFER_CALL_LIMIT`)을 넘으면 시작하기 전에 멈춥니다.
- 같은 맵을 다시 물어도 답이 몇 장 바뀌므로, 새로 만든 응답으로 돌린 숫자는 책과 다를 수 있습니다.

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `FileNotFoundError: 저장 응답 파일 없음: …/saved/llm/ch05-test.jsonl` | 저장 응답 파일이 통째로 없음(노트북만 옮기고 `saved/llm/`을 빼먹음, 또는 `REPO_DIR`가 다른 곳을 가리킴) | 책 저장소의 `ch05/saved/llm/`이 노트북과 같은 저장소 안에 있는지 확인. 키가 있으면 `live=`·`save=True`로 실제 호출 |
| `FileNotFoundError: 저장 응답 없음: ch05-test.jsonl id=… few 1회` | 표본 크기·seed를 바꿔 저장 응답에 없는 맵을 키 없이 물음 | 책 값으로 되돌리거나, 키를 넣고 `live=`로 실제 호출 |
| `주의: 보낸 내용이 저장 응답과 다름(id=…)` | 프롬프트·예시·해상도(`WAFER_RESOLUTION`)를 바꾼 뒤 키 없이 실행 | 경고일 뿐 숫자는 저장 응답 그대로. 바꾼 효과를 보려면 키로 실제 호출 |
| `환경 변수 GOOGLE_API_KEY는 읽지 않음: 이름을 GEMINI_API_KEY로 바꾸기` | 보안 비밀 이름 오타 | 이름을 `GEMINI_API_KEY`로 |
| `ValueError: The least populated class in y has only 1 member, which is too few. …` | 새 불량 장면에서 조기 종료용 검증 분할이 켜진 모델(4장 `hand` 그대로)로 예시 1장을 배움 | `clone(hand).set_params(validation_fraction=None)`(c09) |
| 키를 넣고 `c06`을 돌렸는데 `한도 초과로 남은 건은 저장 응답 사용` | 무료 등급 등에서 분당·하루 호출 한도(429)를 넘음. 셀은 멈추지 않고 그 뒤 맵은 저장 응답으로 채우며 다시 묻지 않는다(뒤 셀은 원래 저장 응답만 씀) | 그대로 진행해도 숫자는 같다. 실제 호출을 다시 보려면 한도가 풀린 뒤(AI Studio에서 한도 확인) `c06`만 다시 실행 |
| `RuntimeError: 고쳐 보기는 c10 셀까지 먼저 실행하세요` | 짧은 길 뒤 `c16`만 실행 | 준비 셀부터 `c10`까지 실행한 뒤 `c16` |
