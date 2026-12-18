from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score)

# 기준선: 학습 세트에서 가장 많은 답('안 산다')만 내는 모델
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
# 기준선은 고를 것이 없어 테스트 세트로 바로 채점해 본다
pred = baseline.predict(X_test)
print("맞힌 수:", (pred == y_test).sum(), "/", len(y_test))
print("정확도:", round(accuracy_score(y_test, pred), 3))
print("재현율:", recall_score(y_test, pred))
# '산다'고 한 적이 없어 정밀도는 계산할 수 없다(경고가 함께 뜬다)
print("정밀도:", precision_score(y_test, pred))
