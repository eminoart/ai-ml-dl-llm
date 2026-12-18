# 검증 PC(CPU 4코어) 약 2분 30초: 2,000건 1에폭을 학습률 두 개로
from transformers.utils import logging
from review_kit import config, cost_1000, steps_plot
from review_kit.plm import fine_tune, load_plm
from review_kit.sample import sample_reviews

logging.set_verbosity_error()  # 불러오기 표는 앞 셀에서 봤으니 숨김
# 틀린 장면: 같은 코드에서 학습률만 크게 바꾸면?(표본은 c05가 만듦)
few = sample_reviews(ft_train, config.WRONG_ROWS)
curves = {}
for rate in (config.FT_RATE, config.WRONG_RATE):
    tok, model = load_plm(*config.SMALL_MODEL)
    _, steps, seconds, proba = fine_tune(model, tok, few, ft_valid,
                                         rate, epochs=1, log_every=5)
    curves[f"학습률 {rate:g}"] = steps
    flag = proba >= 0.5
    print(f"학습률 {rate:g}: 학습 {seconds:.0f}초 · 검증 정확도 "
          f"{(flag == y_fv).mean():.3f} · 불만으로 올린 비율 "
          f"{flag.mean():.1%} · 1,000건당 {cost_1000(y_fv, flag):,}원")
steps_plot(curves, f"리뷰 {len(few):,}건 1에폭: 학습률에 따른 학습 곡선")
