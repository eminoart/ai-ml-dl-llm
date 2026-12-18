# 1장. 이 방문 기록으로 모델을 만들어도 될까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch01/ch01.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch01.ipynb` — 코랩에서 여는 노트북
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `RuntimeError: 데이터를 받지 못함: 인터넷 연결을 확인하고 이 셀을 다시 실행…` (앞줄 `CSV 받기 실패(…): zip으로 다시 시도`) | 인터넷이 끊겼거나 UCI 사이트가 응답하지 않음 | 연결을 확인하고 `c02`를 다시 실행. `archive.ics.uci.edu`가 열리는지 확인 |
| `NameError: name 'df' is not defined` / `name 'train' is not defined` | 세션이 끊겼거나 앞 셀(`c02`·`c06`)을 건너뜀 | 준비 셀부터 `c06`까지 다시 실행. 같은 seed라 분할 결과도 같다 |
| 달 순서로 고친 그래프에서 6월 막대가 비어 있음 | 이 데이터는 6월만 `June`으로 적혀 있음(다른 달은 세 글자). 순서 목록에 `Jun`을 쓰면 `reindex`가 빈칸으로 채움 | 순서 목록에 표에 적힌 그대로 `June`을 쓴다(`c11` 주석) |
