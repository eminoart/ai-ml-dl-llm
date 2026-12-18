# 3장. 구매 예측에 딥러닝·LLM이 필요한가

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch03/ch03.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch03.ipynb` — 코랩에서 여는 노트북
- `make_llm_saved.py` — 제미나이 저장 응답을 직접 다시 만드는 스크립트(선택, 키 필요)
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float` | 전처리 결과(float64)를 `torch.tensor`로 바로 바꿔 신경망에 넣음 | `to_tensor`처럼 `dtype=np.float32`로 바꾼다 |
| `TypeError: can't convert np.ndarray of type numpy.object_. …` | 크기를 맞추지 않은 전처리(`passthrough`)에 `Weekend`(참거짓)가 섞여 배열이 object형 | `np.asarray(X, dtype=np.float32)`로 숫자 배열로 바꾼 뒤 텐서로(`to_tensor`) |
| `TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to a dense numpy array.` | 2장 전처리(원-핫 희소 행렬)를 그대로 `HistGradientBoostingClassifier`에 넣음 | 3장 `preprocess()`는 `sparse_threshold=0`으로 빽빽한 배열을 준다 |
| 순열 중요도가 모든 열에서 0 근처(-0.0011~0.0003) | `permutation_importance`에 `scoring`을 안 줘 정확도로 잼 | `scoring="average_precision"` |
| `FileNotFoundError: 저장 응답 없음: ….jsonl id=… zero 1회` | 키 없이 저장 응답에 없는 행·방식을 물음(표본·예시를 바꿈) | 셀의 표본(`stratified_sample(…, 100/300)`)·예시(`pick_examples`)를 그대로 쓴다 |
