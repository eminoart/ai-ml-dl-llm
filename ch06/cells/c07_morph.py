# 검증 PC(CPU 4코어) 약 25초: 리뷰 약 20만 건 형태소 분석
# 코랩 CPU(2코어)는 1분 안팎 예상. 캐시가 있으면 몇 초
import time
from kiwipiepy import Kiwi
from review_kit import analyze, load_morphs

kiwi = Kiwi()  # 기본 모델. 코어 수만큼 나눠 분석한다
# 책이 만든 예문을 두 단위로 나눠 본다(형태/품사)
print("띄어쓰기 단위:", " | ".join(sample.split()))
print("형태소 단위:", analyze([sample], kiwi)[0])
# 중복 정리한 리뷰 전체를 한 번에 분석하고 드라이브에 남긴다
start = time.perf_counter()
clean["morph"] = load_morphs(clean, kiwi)
morph_seconds = time.perf_counter() - start  # 비교표 작은 줄에 씀
m_train, m_valid, m_test = (clean.loc[part.index, "morph"]
                            for part in (train, valid, test))
print(f"형태소 수(학습 세트): 리뷰당 평균 "
      f"{m_train.str.split().str.len().mean():.1f}개")
