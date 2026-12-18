# CPU에서 몇 분 걸립니다(검증 PC 4코어 약 6분)
import numpy as np
from review_kit import class_recall, lot_fold_scores

# 테스트 세트는 여기서 한 번: 기준선, 손 특징, CNN 세 번, 전이 학습
preds = {"기준선": baseline.predict(np.zeros((len(y_test), 1))),
         "손 특징": hand.predict(X_test)}
for seed, model in cnn_runs.items():
    preds[f"CNN seed {seed}"] = model.predict(maps[test_rows])
preds["전이 학습"] = transfer.predict(V_test)
final = pd.DataFrame([{"방법": name, **wafer_scores(y_test, pred)}
                      for name, pred in preds.items()])
print(final.round(3).to_string(index=False))
# 흔들림: 테스트 세트를 뺀 맵(정상을 덜기 전 학습+검증)을 로트 단위
# 5조각으로 나눠 조각마다 잰다. 배우는 조각만 대표 모델처럼 정상을
# 25% 남기고, 재는 조각은 자연 비율 그대로 둔다
both = np.setdiff1d(np.arange(len(y)), test_rows)
hand_folds = lot_fold_scores(hand, feats.iloc[both], y[both],
                             lots[both], keep=NORMAL_KEEP)
transfer_folds = lot_fold_scores(transfer, vectors[both], y[both],
                                 lots[both], keep=NORMAL_KEEP)
for name, scores in [("손 특징", hand_folds),
                     ("전이 학습", transfer_folds)]:
    print(f"{name} 조각별:", ", ".join(f"{s:.3f}" for s in scores))
