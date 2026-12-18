# 4장. 불량 웨이퍼를 골라내는 데 딥러닝이 필요한가

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch04/ch04.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch04.ipynb` — 코랩에서 여는 노트북
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 데이터와 모델

- **데이터**: MIR-WM811K(웨이퍼 맵 811,457장 중 라벨 있는 172,950장을 씀). Copyright 2015 Jyh-Shing Roger Jang.
- **이용 조건**: 배포 zip 안 `Python/readme.txt`에 따라 재배포·이용(수정 포함)이 허용됩니다. 위 저작권 표시와 조건 목록을 유지하고 아래 두 인용을 함께 적어야 합니다.
  1. Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," IEEE Transactions on Semiconductor Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015, doi: 10.1109/TSM.2014.2364237.
  2. MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015, http://mirlab.org/dataset/public/
- **저장소에 없는 것**: 원 데이터(zip·pkl), 32×32로 줄인 캐시(`.npz`), ResNet-18 특징 벡터.
  - `c02`가 원 배포처 `http://mirlab.org/dataSet/public/MIR-WM811K.zip`(약 345MB, http만 됨)에서 받습니다. 받은 파일의 sha256을 책 값과 견주고, 다르면 pickle을 풀지도 열지도 않고 멈춥니다.
  - 캐시는 드라이브를 연결했으면 `MyDrive/ml-review/ch04/`, 아니면 세션 디스크에 둡니다. 두 번째 실행부터는 캐시만 읽습니다.
- **저장소에 있는 것**
  - `saved/ch04-cnn/*.pt`: 책이 학습한 작은 CNN 가중치 5개. `c11`의 `USE_SAVED = True`로 바꾸면 다시 학습하지 않고 이것을 읽습니다(`c12`·`c13`도 같은 값을 따름).
  - `saved/ch04-compare.csv`(2부 중간 비교표), `saved/verdicts.jsonl`(판정 기록).
- **모델**: ResNet-18 ImageNet 가중치(`IMAGENET1K_V1`, 약 45MB)는 `c14`를 처음 실행할 때 torchvision이 받습니다.
- API 키는 쓰지 않습니다. GPU가 없어도 끝까지 실행됩니다.

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `ValueError: all input arrays must have the same shape` | 크기가 346가지인 맵을 줄이지 않고 `np.stack` | `shrink`로 32×32로 먼저 줄인다 |
| `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()` | 라벨 없는 행의 `failureType`이 문자열이 아니라 배열이라 `== "none"` 비교가 깨짐 | `isinstance(v, str)`로 라벨 있는 행만 남긴다(`labeled_table`) |
| `ValueError: sha256 다름: 받은 파일 …. pickle은 열 때 코드를 실행할 수 있어 열지 않고 멈춥니다. …` | 받은 zip이 책 파일과 다름(받다가 깨짐, 또는 배포 파일이 바뀜·중간에서 바뀜) | 메시지대로 zip을 지우고 다시 실행. 배포처가 바꾼 것을 확인했을 때만 `load_wafers(allow_mismatch=True)` |
| `RuntimeError: 고쳐 보기는 c09·c16 셀까지 먼저 실행하세요` | 같은 세션에서 짧은 길(`c07`)이나 `c01`만 실행한 뒤 `c20`(전에는 `NameError: name 'clone' is not defined`) | 준비 셀부터 `c16`까지 실행한 뒤 `c20` |
| `ModuleNotFoundError: No module named 'review_kit'` | 세션이 새로 시작된 뒤 `c20`만 실행(준비 셀 `c01`이 경로를 넣음) | 준비 셀부터 `c16`까지 실행한 뒤 `c20` |
| `URLError: <urlopen error [Errno 104] Connection reset by peer>`(curl은 `(35) Recv failure: Connection reset by peer`) | 주소를 `https://`로 바꿔 받음. 원 배포처는 http만 된다 | `http://mirlab.org/dataSet/public/MIR-WM811K.zip` 그대로. 그래서 sha256을 맞춰 본다 |
| 맵 칸 값이 0·1·2가 아니라 0.004 같은 값(고유값 94개) | `interpolate(mode="bilinear")`로 줄임 | 가장 가까운 칸(`nearest`, `shrink`) |
