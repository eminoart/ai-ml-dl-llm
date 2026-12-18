from review_kit import (cost_1000, flag_scores, lexicon_hits,
                        lexicon_score, substring_only)

# 0번 기준선 형태소 일치판: 같은 단어 목록을 형태소와 맞춰 센다
morph_sample = analyze([sample], kiwi)[0]
print(sample, "→", lexicon_hits(morph_sample, "형태소 일치"))
lex_valid = lexicon_score(m_valid, "형태소 일치")
found = flag_scores(y_valid, lex_valid >= 1)
print(f"단어 목록(형태소 일치) 검증 세트: 1,000건당 "
      f"{cost_1000(y_valid, lex_valid >= 1):,}원 · 재현율 "
      f"{found['재현율']:.3f} · 정밀도 {found['정밀도']:.3f}")
# 부분 문자열로만 걸린 리뷰 수(학습 세트, 단어별 상위 5개)
only = substring_only(train["text"], m_train)
print("부분 문자열로만 걸림:", ", ".join(
    f"'{w}' {n:,}건" for w, n in only.head(5).items()))
