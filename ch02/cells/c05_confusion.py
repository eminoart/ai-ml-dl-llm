import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from review_kit import use_korean_font

use_korean_font()
labels = ["안 산다", "산다"]
pairs = [("기준선", baseline), ("로지스틱 회귀", logit)]
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (name, model) in zip(axes, pairs):
    pred = model.predict(X_valid)
    # 행은 실제 답, 열은 모델의 답. [[TN, FP], [FN, TP]] 순서
    print(name, confusion_matrix(y_valid, pred).tolist())
    ConfusionMatrixDisplay.from_predictions(
        y_valid, pred, display_labels=labels, ax=ax, colorbar=False)
    ax.set_title(name)
    ax.set_xlabel("모델의 답")
    ax.set_ylabel("실제 답")
fig.tight_layout()  # 두 그림의 글자가 겹치지 않게 간격을 맞춘다
plt.show()
