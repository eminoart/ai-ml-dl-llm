from sklearn.base import clone
from review_kit import defect_recall, random_split, shared_maps

# 틀린 장면: 로트를 보지 않고 웨이퍼를 무작위로 60/20/20 나누면
rand_train, rand_valid, _ = random_split(y)
rand_train = thin_normal(rand_train, y, NORMAL_KEEP)
digests = info["digest"].to_numpy()  # 줄이기 전 맵의 지문
for name, (fit, check) in {"무작위": (rand_train, rand_valid),
                           "로트 단위": (train_rows, valid_rows)}.items():
    print(f"{name}: 학습·검증 양쪽에 든 로트 "
          f"{shared_lots(lots, fit, check):,}개, 검증 맵 중 학습에 "
          f"똑같은 맵이 있는 것 {shared_maps(digests, fit, check):,}장")
# 같은 모델(손 특징 대표)을 무작위로 나눈 학습 세트로 다시 배운다
leaky = clone(hand).fit(feats.iloc[rand_train], y[rand_train])
random_score = defect_recall(y[rand_valid],
                             leaky.predict(feats.iloc[rand_valid]))
lot_score = tuned.set_index("모델").loc[hand_name, "결함 8종 평균 재현율"]
print(f"검증 세트 결함 8종 평균 재현율: 무작위 {random_score:.3f}, "
      f"로트 단위 {lot_score:.3f}(차이 {random_score - lot_score:+.3f})")
