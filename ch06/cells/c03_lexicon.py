import numpy as np
from review_kit import (LEXICON, MISSED_COMPLAINT, REVIEW_COST,
                        cost_1000, flag_scores, lexicon_hits,
                        lexicon_score, top_words)

# 단어 목록은 학습 세트에서만 고른다: 별점 쪽마다 자주 나온 말
for label, side in ((1, "불만"), (0, "불만 아님")):
    words = top_words(train.loc[train["label"] == label, "text"], 12)
    print(f"{side} 쪽 상위 12:", " ".join(words))
for side, words in LEXICON.items():  # 책이 고른 목록(쪽마다 20개)
    print(f"목록 {side}:", " ".join(words))
# 0번 기준선: 불만 쪽 단어 수 − 아닌 쪽 단어 수가 1 이상이면 불만
word_valid = lexicon_score(valid["text"])
found = flag_scores(y_valid, word_valid >= 1)
print(f"단어 목록(부분 문자열) 검증 세트: 1,000건당 "
      f"{cost_1000(y_valid, word_valid >= 1):,}원 · 재현율 "
      f"{found['재현율']:.3f} · 정밀도 {found['정밀도']:.3f}")
nobody = cost_1000(y_valid, np.zeros(len(y_valid)))  # 하나도 안 올림
everyone = cost_1000(y_valid, np.ones(len(y_valid)))  # 모두 올림
print(f"기준선 두 줄: 전부 불만 아님 {nobody:,}원 · 전부 불만 "
      f"{everyone:,}원(가정: 잘못 올린 리뷰 {REVIEW_COST:,}원, 놓친 "
      f"불만 {MISSED_COMPLAINT:,}원, 출처 없는 책의 가정)")
# 틀린 장면: 책이 만든 예문. '편안'의 '안'이 불만 쪽에 걸린다
sample = "배송이 빨라서 편안했어요"
print(sample, "→", lexicon_hits(sample))
