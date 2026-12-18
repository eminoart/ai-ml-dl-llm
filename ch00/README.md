# 0장. 실습 환경: 이 책을 코랩 무료 GPU로 끝낼 수 있을까

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/ai-ml-dl-llm/blob/main/ch00/ch00.ipynb)

실습 장소: 구글 코랩(브라우저)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cells/` — 노트북 셀의 원본(파일 하나가 셀 하나, 첫 줄은 셀 이름표)
- `review_kit/` — 이 책의 검수 도구 모음(준비 셀이 불러옴)
- `saved/` — 저장 결과(키·GPU 없이 짧은 길로 따라 할 때 읽음)
- `ch00.ipynb` — 코랩에서 여는 노트북
- `requirements.txt` — 이 장이 쓰는 패키지와 고정 버전

## 자주 겪을 오류

오류는 맨 아래 줄부터 읽습니다. 표에 없으면 오류 메시지 전체를 제미나이에게 붙여 물어보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `NameError: name 'counts' is not defined` | 세션이 끊겨 변수가 사라짐(또는 앞 셀을 건너뜀) | 준비 셀부터 다시 실행, 저장해 둔 결과는 드라이브에서 읽기 |
| 그래프 한글이 네모, `Glyph … missing from font(s) DejaVu Sans` 경고 | 기본 글꼴에 한글이 없음 | 준비 셀로 `koreanize-matplotlib` 설치 후 `use_korean_font()` 실행 |
| `koreanize-matplotlib 불러오기 실패(No module named 'distutils'): 글꼴 직접 등록` | koreanize-matplotlib 0.1.1이 Python 3.12부터 빠진 distutils를 씀. setuptools의 대체가 없는 환경에서 남(코랩 기본 목록에는 setuptools 80.10.2 있음) | 그대로 진행해도 됨: `use_korean_font()`가 패키지 안의 나눔 글꼴 파일을 직접 등록해 한글이 보인다. 없애려면 `%pip install setuptools` 뒤 재시작 |
| `RuntimeError: 한글 글꼴 없음: 준비 셀을 다시 실행해 koreanize-matplotlib 설치` | 준비 셀을 건너뛰어 글꼴 패키지가 없음 | 준비 셀부터 다시 |
| `저장 응답 없음: ch00-hello.json은 자리표시(실제 호출 전)` | 저장 응답이 아직 채워지지 않음 | 키를 등록하거나, 저장 응답이 채워진 저장소를 다시 복제 |
