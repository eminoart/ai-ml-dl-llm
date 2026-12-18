# 검증 PC(CPU 4코어) 약 5분. USE_SAVED = True면 몇 초
import pandas as pd
from review_kit import class_weights, cnn_or_saved, loss_plot
from review_kit import wafer_scores

# GPU가 없고 시간이 없으면 True: 저장해 둔 학습 결과를 읽는다
USE_SAVED = False
# 손실 무게 두 가지: 없음 / 패턴 수에 반비례(드문 패턴을 틀리면 크게)
weights = {"없음": ("none", None),
           "반비례": ("inverse", class_weights(y_train))}
cnns, rows = {}, []
for label, (key, weight) in weights.items():
    model = cnn_or_saved(f"{key}-42", USE_SAVED, maps[train_rows],
                         y_train, maps[valid_rows], y_valid,
                         seed=SEED, weight=weight, device=device)
    cnns[label] = model
    rows.append({"무게": label, "최저 에폭": model.best_epoch,
                 "학습(초)": round(model.seconds),
                 **wafer_scores(y_valid,
                                model.predict(maps[valid_rows]))})
cnn_tuned = pd.DataFrame(rows)
print(cnn_tuned.round(3).to_string(index=False))
cnn_label = cnn_tuned.loc[cnn_tuned["결함 8종 평균 재현율"].idxmax(), "무게"]
print("고른 손실 무게:", cnn_label, "/ 학습한 장치:",
      cnns[cnn_label].settings["trained_on"])
loss_plot({f"CNN(무게 {cnn_label})": cnns[cnn_label].history},
          ylim=(0, 1.5))
