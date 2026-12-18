# AI에게 맡기고 판단하는 머신러닝, 딥러닝·LLM까지

데이터 분석부터 CNN·트랜스포머·RAG까지, 같은 데이터로 견주고 고르는 파이썬 실습

**실습 사이트: https://eminoart.github.io/ai-ml-dl-llm/** — 장마다 '코랩에서 열기' 버튼이 있습니다.

책 「AI에게 맡기고 판단하는 머신러닝, 딥러닝·LLM까지」(이민호·이진범 지음, 퍼플)의 예제 저장소입니다. 장마다 같은 문제를 전통 머신러닝, 딥러닝, LLM 세 방법으로 풀고, 비용과 흔들림 범위로 어느 쪽을 쓸지 판정합니다.

## 쓰는 법

1. 아래 표에서 장의 **열기**(또는 장 폴더 README의 Open in Colab 배지)를 누르면 구글 코랩에서 노트북이 열립니다.
2. **파일 > 드라이브에 사본 저장**을 고르고, 열린 사본에서 작업합니다.
3. 첫 셀(준비 셀)부터 위에서 차례로 실행합니다. 준비 셀이 이 저장소의 `main` 브랜치를 받아 `review_kit`을 불러옵니다.

설치는 필요 없습니다. 키가 없거나 GPU가 없어도 `saved/`의 저장 결과로 짧은 길을 따라 할 수 있습니다. 제미나이 API 키는 코랩 **보안 비밀**에 넣고, 코드나 노트북에 직접 적지 않습니다.

## 장 목록

| 장 | 제목 | 다루는 기술 | 코랩 |
|---|---|---|---|
| [0장](ch00/) | 실습 환경: 이 책을 코랩 무료 GPU로 끝낼 수 있을까 | Google Colab · Gemini API · 버전 고정 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch00/ch00.ipynb) |
| [1장](ch01/) | 이 방문 기록으로 모델을 만들어도 될까 | 탐색적 분석(EDA) · 데이터 누수 · 층화 분할 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch01/ch01.ipynb) |
| [2장](ch02/) | 정확도 84%, 믿어도 될까 | 로지스틱 회귀 · 결정 트리 · 혼동행렬 · 임곗값 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch02/ch02.ipynb) |
| [3장](ch03/) | 구매 예측에 딥러닝·LLM이 필요한가 | 랜덤 포레스트 · 부스팅 · SHAP · MLP · LLM 분류 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch03/ch03.ipynb) |
| [4장](ch04/) | 불량 웨이퍼를 골라내는 데 딥러닝이 필요한가 | CNN · ResNet-18 전이 학습 · 데이터 증강 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch04/ch04.ipynb) |
| [5장](ch05/) | 새 불량은 LLM에게 그림만 보여 주면 될까 | 멀티모달 LLM · few-shot · 라벨 오류 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch05/ch05.ipynb) |
| [6장](ch06/) | 불만 리뷰를 단어 빈도만으로 골라낼 수 있을까 | 형태소 분석 · TF-IDF · 로지스틱 회귀 · Word2Vec(개념) | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch06/ch06.ipynb) |
| [7장](ch07/) | 리뷰 수만 건, LLM에게 맡길 만한가 | RNN·LSTM(개념) · 어텐션 · 트랜스포머 · KoELECTRA 미세 조정 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch07/ch07.ipynb) |
| [8장](ch08/) | '예'와 '아니요'를 알아듣는 데 딥러닝이 필요한가 | MFCC · wav2vec2 임베딩 · 오디오 LLM | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch08/ch08.ipynb) |
| [9장](ch09/) | 받아쓰기에 큰 모델이 필요한가, 합성 음성은 들려줘도 될까 | Seq2Seq · Whisper · TTS · CER | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch09/ch09.ipynb) |
| [10장](ch10/) | 위험 장면을 찾는 데 영상 LLM이 필요한가 | 프레임 샘플링 · ResNet-18 임베딩 · 영상 LLM | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch10/ch10.ipynb) |
| [11장](ch11/) | 사내 문서 질문에 답하려면 지식그래프까지 필요한가 | BM25 · 벡터 검색(e5) · 지식그래프 · GraphRAG(개념) | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch11/ch11.ipynb) |
| [12장](ch12/) | "왜 이 모델이죠?"에 무엇으로 답할까 | 부트스트랩 · 판정 지도 · 모델 선택 보고서 | [열기](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch12/ch12.ipynb) |

## 장 폴더 구성

- `chNN.ipynb` — 코랩에서 여는 노트북
- `cells/` — 노트북 셀의 원본(책의 코드 블록과 같음)
- `review_kit/` — 이 책의 검수 도구 모음(장마다 앞 장 것을 이어받아 늘어남)
- `saved/` — 저장 결과(학습한 작은 모델, 제미나이 저장 응답, 비교표, 판정 기록)
- `requirements.txt` — 고정 버전

## 판과 버전

노트북은 늘 `main` 브랜치(저장소의 최신 코드)를 받습니다. 책을 낸 뒤 고친 내용도 함께 받으므로, 출력이 책과 다르면 아래 '바뀐 점'을 보세요. 버전은 2026년 12월 코랩 런타임에 맞췄습니다(Python 3.13.18과 코랩 기본 패키지, 장별 `requirements.txt`).

## 바뀐 점

책 1쇄(2026년 12월)와 출력이 달라지는 수정을 하면 여기에 날짜·장·내용을 적습니다.

- 2026-12-18: 책 1쇄와 같은 코드로 처음 올림

## 데이터와 모델

공개 데이터와 사전학습 모델은 이 저장소에 넣지 않고 노트북이 원 배포처에서 직접 받습니다. 출처와 이용 조건은 장 폴더 README의 '데이터와 모델' 절에 있습니다. 11·12장의 사내 문서와 질문, 10장의 창고 영상은 책의 코드가 만든 가상 자료입니다.

## 라이선스

코드는 [MIT 라이선스](LICENSE)입니다. 데이터·사전학습 모델은 각 배포처의 조건을 따릅니다.
