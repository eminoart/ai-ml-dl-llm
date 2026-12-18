# 2장. 정확도 84%, 믿어도 될까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch02/ch02.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch02.ipynb` — 코랩에서 여는 노트북
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `ConvergenceWarning: lbfgs failed to converge (status=1): STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT. Increase the number of iterations (max_iter) or scale the data as shown in: …` | 숫자 열 크기를 맞추지 않고 로지스틱 회귀를 학습. 이 데이터는 `max_iter=1000`으로 늘려도 경고가 남음 | `make_logistic`처럼 `StandardScaler`를 파이프라인에 넣는다(넣으면 70번 반복에서 수렴) |
| `ValueError: could not convert string to float: 'Feb'` | 글자 열(`Month`)을 전처리 없이 모델에 넣음 | `OneHotEncoder`를 쓰는 파이프라인(`make_logistic`·`make_tree`)으로 학습 |
| `UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 due to no predicted samples.` | 모델이 '산다'를 한 번도 내지 않아 정밀도의 분모가 0(기준선) | 오류가 아니다. 표에서는 `zero_division=0`으로 0을 적는다(`score_row`) |
| `ValueError: All arrays must be of the same length` | `precision_recall_curve`의 결과로 표를 만들 때. precision·recall은 2,442개, thresholds는 2,441개 | `precision[:-1]`, `recall[:-1]`로 길이를 맞춘다. 이 장은 `pick_threshold`로 직접 훑는다 |
