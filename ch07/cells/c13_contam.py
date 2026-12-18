# 검증 PC(CPU 4코어) 약 17분: 테스트 리뷰를 섞어 한 번 더 미세 조정
# USE_SAVED는 c07 셀에서 정한 값을 따른다(True면 몇 초)
from review_kit import contam_plot
from review_kit.sample import mix_test

# 책이 만든 오염: 테스트 리뷰 2,000건을 학습 2만 건에 일부러 섞는다
mixed, leaked = mix_test(ft_train, test)
contam = run_or_saved("contam-42", USE_SAVED, config.SMALL_MODEL,
                      mixed, ft_valid, test, seed=42,
                      rate=config.FT_RATE)
cut, _ = pick_cut(y_fv, contam.valid["proba"])
dirty = contam.test["proba"].to_numpy() >= cut
clean = ft_preds[42]  # 섞지 않고 학습한 같은 seed 모델
part = f"섞인 {int(leaked.sum()):,}건"
rest = "섞이지 않은 테스트"
scores = {
    f"{part}(오염 모델)": cost_1000(y_test[leaked], dirty[leaked]),
    f"{part}(깨끗한 seed 42)": cost_1000(y_test[leaked], clean[leaked]),
    f"{rest}(오염 모델)": cost_1000(y_test[~leaked], dirty[~leaked]),
    f"{rest}(깨끗한 seed 42)": cost_1000(y_test[~leaked],
                                       clean[~leaked])}
for name, value in scores.items():
    print(f"{name}: 1,000건당 {value:,}원")
# 같은 리뷰에서 깨끗한 모델보다 낮아진 만큼을 두 쪽에서 재고 뺀다.
# 뽑힌 2,000건이 원래 쉬운 몫이었던 효과는 이렇게 빠진다
drop_leaked = (scores[f"{part}(깨끗한 seed 42)"]
               - scores[f"{part}(오염 모델)"])
drop_rest = (scores[f"{rest}(깨끗한 seed 42)"]
             - scores[f"{rest}(오염 모델)"])
print(f"깨끗한 모델보다 낮아진 만큼: 섞인 쪽 {drop_leaked:,}원 · "
      f"섞이지 않은 쪽 {drop_rest:,}원")
print(f"부풀림(차이의 차이): {drop_leaked - drop_rest:,}원")
contam_plot(scores, "책이 만든 오염: 학습에 섞인 테스트 리뷰는 점수가 "
            "좋아 보인다", note=f"따로 표시: 공개 모델(같은 파일로 "
            f"학습했다고 밝힘) 같은 {len(test_1000):,}건 "
            f"{public_1000:,}원")
