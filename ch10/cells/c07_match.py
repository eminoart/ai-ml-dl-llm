# c07_match
from review_kit.video import match_events

# 구간 일치 채점을 손으로: 정답 2건, 어느 방법이 고른 구간 3건(초)
answer = [(3.3, 5.2), (9.3, 9.8)]
picked = [(3.0, 5.0), (11.0, 12.0), (20.0, 22.0)]
for tol in (config.MATCH_TOL, 1.0):
    pairs, missed, false = match_events(picked, answer, tol)
    print(f"시작 허용 ±{tol:.0f}초: 찾음 "
          f"{[(picked[i], answer[j]) for i, j in pairs]} · 놓침 "
          f"{[answer[j] for j in missed]} · 헛경보 "
          f"{[picked[i] for i in false]}")
