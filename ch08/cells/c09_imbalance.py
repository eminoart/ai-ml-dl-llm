import numpy as np
from review_kit.audio import ars_cost_1000, decide

# 틀린 장면: 원래 비율 그대로 채점하면? 공식 테스트 목록 전부
official = table[table["split"] == "테스트"]
shares = official["label"].value_counts(normalize=True)
print(f"공식 테스트 {len(official):,}개: " + " · ".join(
    f"{label} {share:.1%}" for label, share in shares.items()))
# 무엇이 들려도 '모르는 말'이라고 답하는 모델(모두 넘김과 같다)
lazy = np.full(len(official), "모르는 말", dtype=object)
y_official = official["label"].to_numpy()
cost = ars_cost_1000(y_official, decide(lazy, np.ones(len(lazy)), 0),
                     ratio=shares.to_dict())
print(f"'모르는 말'만 답해도 정확도 {(lazy == y_official).mean():.1%}"
      f" · 1,000건당 가정 비용 {cost:,}원(아낀 돈 0원)")
