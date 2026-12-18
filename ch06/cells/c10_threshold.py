import time
import pandas as pd
from review_kit import cost_1000, cut_table, flag_scores, pick_cut
from review_kit.report import show
from review_kit.sentiment import COST, FORMATS, PROB_CUTS, WORD_CUTS

# 가정 비용으로 임곗값 고르기(검증 세트). 단어 목록은 점수
# (불만 − 아님) 기준, 두 모델은 불만 확률 기준
valid_scores = {
    "단어 목록(부분 문자열)": word_valid,
    "단어 목록(형태소 일치)": lex_valid,
    "띄어쓰기 단위": space_model.predict_proba(valid["text"])[:, 1],
    "형태소 단위": morph_model.predict_proba(m_valid)[:, 1]}
cuts, cut_rows = {}, []
for name, score in valid_scores.items():
    words = name.startswith("단어")
    cuts[name], table = pick_cut(y_valid, score,
                                 WORD_CUTS if words else PROB_CUTS)
    default = 1 if words else 0.5  # 고르기 전 기본 임곗값
    cut_rows.append({"방법": name, "기본 임곗값": default,
                     "기본일 때": cost_1000(y_valid, score >= default),
                     "고른 임곗값": cuts[name],
                     "고른 뒤": int(table[COST].min())})
won, plain = "{:,}".format, "{:g}".format  # 표 칸 숫자 꼴
show(pd.DataFrame(cut_rows), formatters={
    "기본 임곗값": plain, "기본일 때": won, "고른 임곗값": plain,
    "고른 뒤": won})
print("형태소 단위 모델, 임곗값마다(검증 세트):")
show(cut_table(y_valid, valid_scores["형태소 단위"],
               (0.1, 0.2, 0.3, 0.5, 0.7)), formatters=FORMATS)
# 테스트 세트는 여기서 한 번: 검증 세트에서 고른 임곗값 그대로
inputs = {"단어 목록(부분 문자열)": (test["text"], "부분 문자열"),
          "단어 목록(형태소 일치)": (m_test, "형태소 일치"),
          "띄어쓰기 단위": (test["text"], space_model),
          "형태소 단위": (m_test, morph_model)}
test_scores, seconds = {}, {}
for name, (X, how) in inputs.items():
    start = time.perf_counter()
    if name.startswith("단어"):  # how는 단어를 맞추는 방식
        test_scores[name] = lexicon_score(X, how)
    else:  # how는 배운 모델
        test_scores[name] = how.predict_proba(X)[:, 1]
    seconds[name] = time.perf_counter() - start
preds = {n: test_scores[n] >= cuts[n] for n in test_scores}
final = pd.DataFrame([{"방법": n, **flag_scores(y_test, p),
                       COST: cost_1000(y_test, p)}
                      for n, p in preds.items()])
show(final, formatters=FORMATS)
