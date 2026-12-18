# 검증 PC(CPU 4코어) 약 30초(특징 계산 15초 + 부스팅 학습)
from sklearn.ensemble import HistGradientBoostingClassifier
from review_kit import SEED, load_cnn, wafer_features, wafer_scores

# 4장 손 특징 대표(부스팅, 무게 반비례)를 같은 seed로 다시 배운다
feats = wafer_features(maps)
hand_name = "부스팅(무게 반비례)"
hand = HistGradientBoostingClassifier(class_weight="balanced",
                                      random_state=SEED)
hand.fit(feats.iloc[train_rows], y_train)
# 4장 작은 CNN 세 번(seed 42·43·44)은 저장해 둔 가중치를 읽는다
cnn_runs = {seed: load_cnn(f"inverse-{seed}") for seed in (42, 43, 44)}
CNN_MID = 44  # 4장 테스트 세트에서 세 번 중 가운데 값이던 seed
# 4장 표와 같은 숫자가 나오나: 테스트 세트 전체로 확인한다
for name, model, X in [("손 특징", hand, feats.iloc[test_rows]),
                       (f"작은 CNN seed {CNN_MID}", cnn_runs[CNN_MID],
                        maps[test_rows])]:
    scores = wafer_scores(y_test, model.predict(X))
    print(f"{name}: 테스트 세트 결함 8종 평균 재현율 "
          f"{scores['결함 8종 평균 재현율']:.3f}")
