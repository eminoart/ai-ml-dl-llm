# 검증 PC(CPU 4코어) 약 30초: 6장 형태소 모델을 다시 배운다
# (6장 형태소 분석 캐시가 드라이브에 있으면 분석은 몇 초)
from kiwipiepy import Kiwi
from review_kit import load_morphs, make_model, mask, word_contrib

# 6장 형태소 단위 모델(C 1.0, 임곗값 0.30)을 같은 데이터로 다시 배운다
clean["morph"] = load_morphs(clean, Kiwi())
m_train, m_valid, m_test = (clean.loc[part.index, "morph"]
                            for part in (train, valid, test))
morph_model = make_model(1.0).fit(m_train, train["label"])
morph_test = morph_model.predict_proba(m_test)[:, 1]
print("6장 저장 예측과 같은가:",
      ((morph_test >= 0.30) == preds6["morph"]).all())
# 같은 리뷰 3건: LLM 이유 문장 대 6장 단어별 기여 상위 3개
# (둘 다 불만으로 맞힌 40자 이내 짧은 글, 숫자·영문 없는 글)
first = answers[answers["run"] == 1].set_index("id")
texts = test_1000["text"]
picks = [row for row in test_1000.index
         if test_1000.loc[row, "label"] == 1
         and first.loc[row, "pred"] == 1 and same6.loc[row, "morph"]
         and len(texts[row]) <= 40 and mask(texts[row]) == texts[row]]
where = dict(zip(test["row"], m_test))  # 행 번호 → 형태소 글
for row in picks[:3]:
    top = word_contrib(morph_model, where[row]).head(3)
    print(f'리뷰: "{texts[row]}"')
    print(f"  LLM 이유: {first.loc[row, 'reason']}")
    print("  6장 기여 상위 3:", ", ".join(
        f"{w.rsplit('/', 1)[0]} {v:+.2f}" for w, v in top.items()))
