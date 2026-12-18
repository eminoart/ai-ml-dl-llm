import numpy as np
from sklearn.dummy import DummyClassifier
from review_kit import wafer_scores

# 기준선: 무엇이 오든 가장 많은 패턴(정상)이라고 답한다
baseline = DummyClassifier(strategy="most_frequent")
blank = np.zeros((len(y_train), 1))  # 기준선은 입력을 보지 않는다
baseline.fit(blank, y_train)
guess = baseline.predict(np.zeros((len(y_valid), 1)))
for name, value in wafer_scores(y_valid, guess).items():
    print(f"검증 세트 {name}: {value:.3f}")
