# 검증 PC(CPU 4코어) 약 30초: 두 모델을 5번씩 다시 배운다
import numpy as np
from review_kit import fold_costs

# 1부와 같은 흔들림 범위: 학습+검증을 5조각으로 나눠 4조각으로
# 배우고 남은 조각을 잰다. 단어 목록은 배우지 않아 재기만 한다
both_text = pd.concat([train["text"], valid["text"]]).to_numpy()
both_morph = pd.concat([m_train, m_valid]).to_numpy()
y_both = np.concatenate([y_train, y_valid])
fold_inputs = {
    "단어 목록(부분 문자열)": (None, lexicon_score(both_text)),
    "단어 목록(형태소 일치)":
        (None, lexicon_score(both_morph, "형태소 일치")),
    "띄어쓰기 단위": (space_model, both_text),
    "형태소 단위": (morph_model, both_morph)}
spread, fold_scores = {}, {}  # 조각별 점수는 고쳐 보기(c16)가 씀
for name, (model, X) in fold_inputs.items():
    spread[name], fold_scores[name] = fold_costs(model, X, y_both,
                                                 cuts[name])
    print(f"{name}: {min(spread[name]):,}~{max(spread[name]):,}원"
          f"(조각별 {', '.join(f'{c:,}' for c in spread[name])})")
