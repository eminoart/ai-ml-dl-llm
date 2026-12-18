# 검증 PC(CPU 4코어) 약 30초: 손 특징 모델을 10번 다시 배운다
import pandas as pd
from sklearn.base import clone
from review_kit import holdout_scores

# 새 불량 흉내: 이 패턴을 학습에서 빼고 예시 0·1·5·20장만 되돌린다
NEW_DEFECT = "Donut"
kind = CLASSES.index(NEW_DEFECT)
new_ids = llm_rows[y[llm_rows] == kind]  # 잴 맵(Donut 40장)
# 200장 표본의 다른 맵도 넣어 Donut이 아닌데 Donut이라 하는지 센다
check_rows = np.union1d(new_ids, test_200)
# 예시가 1장이면 조기 종료용 검증 분할(패턴마다 2장 이상)이 깨져서
# 이 장면에서만 그 분할을 껐다(조기 종료는 학습 데이터 손실로 잰다)
# clone: hand와 설정만 같은, 아직 배우지 않은 모델을 새로 만든다
holdout_model = clone(hand).set_params(validation_fraction=None)
# 예시 1·5·20장은 예시를 고르는 seed 42·43·44로 세 번씩 배운다
curve, first = holdout_scores(holdout_model, feats, y, train_rows,
                              check_rows, kind)
span = curve.groupby("예시(장)").agg(["min", "max"])
table = span[["재현율", "잘못 보냄"]]
print(table.to_string(float_format="{:.3f}".format))
# 조기 종료가 학습 데이터 손실을 보면 멈추는지 반복 수로 확인한다
low, high = curve["반복"].min(), curve["반복"].max()
iters = f"{low}번" if low == high else f"{low}~{high}번"
print(f"학습 반복: {iters}(max_iter {holdout_model.max_iter}), "
      f"4장 모델은 {hand.n_iter_}번")
went = pd.Series(CLASSES)[first].value_counts()
print(f"예시 0장: {NEW_DEFECT} {len(new_ids)}장이 간 곳 "
      + ", ".join(f"{name} {count}장" for name, count in went.items()))
