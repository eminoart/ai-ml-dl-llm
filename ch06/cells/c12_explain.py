import numpy as np
from review_kit import (contrib_plot, mask, total_contrib, word_contrib,
                        word_weights)
from review_kit.text import KEEP_TAGS

# 단어별 기여: 형태소 단위 모델의 계수가 가장 큰 말(쪽마다 10개)
weights = word_weights(morph_model, 10)
contrib_plot(weights.set_index("말")["계수"],
             "형태소 단위 모델: 계수가 큰 말(불만 쪽 10 · 아닌 쪽 10)",
             "계수")
# 고객경험팀에 보낼 한 문장: 불만으로 올린 테스트 리뷰에서 기여를
# 모두 더해 가장 큰 말 세 개(뜻을 가진 말만, 품사는 떼고 쓴다)
flagged = m_test[preds["형태소 단위"]]
top = total_contrib(morph_model, flagged, 3, KEEP_TAGS)
names = "·".join(word.rsplit("/", 1)[0] for word in top.index)
print(f"불만으로 고른 리뷰 {len(flagged):,}건은 주로 '{names}' 같은 "
      "말 때문에 골랐습니다(단어별 기여 합 상위 3).")
# 리뷰 한 건: 불만을 맞힌 테스트 리뷰 중 '좋'과 '않'이 함께 든
# 짧은 글 첫 건(숫자·영문이 없는 40자 이내)
texts = test["text"].to_numpy()
proba = test_scores["형태소 단위"]
short = np.array([len(t) <= 40 and mask(t) == t for t in texts])
pick = (y_test == 1) & (proba >= 0.9) & short
for part in ("좋/VA", "않/VX"):
    pick &= m_test.str.contains(part, regex=False).to_numpy()
one = int(np.flatnonzero(pick)[0])
contrib = word_contrib(morph_model, m_test.iloc[one])
print(f'리뷰: "{texts[one]}" · 불만 확률 {proba[one]:.2f}')
contrib_plot(contrib.head(10), "리뷰 한 건의 단어별 기여(큰 순서 10개)",
             "TF-IDF 값 × 계수")
