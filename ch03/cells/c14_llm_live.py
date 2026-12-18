from review_kit.llm import find_key

# 키가 있으면 검증 표본 앞 20건만 실제로 물어 저장 응답과 견준다
if find_key():
    live = llm_predict(texts.iloc[:20], shots, cache="ch03-valid",
                       live=20)
    kept = llm_predict(texts.iloc[:20], shots, cache="ch03-valid")
    gap = (live["buy_prob"] - kept["buy_prob"]).abs()
    print(f"저장 응답과 확률 차이: 평균 {gap.mean():.3f}, "
          f"최대 {gap.max():.3f}")
else:
    print("키 없음: 이 셀은 건너뛰고 저장 응답으로 이어 갑니다")
