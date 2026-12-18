# c06_truth
import numpy as np
from review_kit.video import agreement

# 정답은 영상을 만든 코드가 안다. 근접의 거리 문턱만 두 값으로
for name, gap in config.NEAR_GAPS.items():
    kinds = truths[name]["kind"].value_counts()
    long = (truths[name]["end"] - truths[name]["start"]).sum()
    print(f"정답 {name}(지게차와 {gap}픽셀 이하): 근접 "
          f"{kinds.get('근접', 0)}건 · 물건 떨어짐 "
          f"{kinds.get('물건 떨어짐', 0)}건 · 위험 구간 합 {long:.1f}초")
# 합성 영상의 한계: 위험 사건이 실제 현장보다 훨씬 촘촘하다
per_hour = len(truth) / (seconds / 3600)
print(f"위험 사건 밀도: 채점 영상 {seconds}초에 {len(truth)}건 = "
      f"1시간에 약 {per_hour:,.0f}건꼴(정답 {config.NEAR_MAIN})")
# 정답의 흔들림: B를 정답으로 놓고 A를 채점하면
same = agreement(truths["A"], truths["B"])
print(f"A·B가 같은 사건으로 본 것 {same['same']}건 · B에만 있는 사건 "
      f"{same['only_b']}건 · 시작 차이 가운데 "
      f"{np.median(same['shifts']):+.1f}초")
