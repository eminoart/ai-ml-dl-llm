from review_kit import fit_text_model, keep_tags
from review_kit.sentiment import COST

# 형태소 단위: 띄어쓰기 단위와 똑같이 배우되 나누는 단위만 바꾼다
morph_model, morph_cut, morph_tune = fit_text_model(
    m_train, y_train, m_valid, y_valid)
# 참고 두 줄: 품사를 거른 표, 개수만 센 표(BoW). 비교표에는 넣지 않음
_, _, kept_tune = fit_text_model(
    m_train.map(keep_tags), y_train, m_valid.map(keep_tags), y_valid,
    show_table=False)
_, _, bow_tune = fit_text_model(m_train, y_train, m_valid, y_valid,
                                counts=True, show_table=False)
for name, tune in (("품사 거르기(명사·용언·부사 + 안·못·않)",
                    kept_tune), ("개수만 센 표(BoW)", bow_tune)):
    best = tune.loc[tune[COST].idxmin()]
    print(f"참고 {name}: 검증 세트 1,000건당 {int(best[COST]):,}원"
          f"(C {best['C']})")
