from review_kit import make_logistic

# 숫자 열은 크기를 맞추고 범주 열은 원-핫으로 바꾼 뒤 로지스틱 회귀
logit = make_logistic(X_train.columns)
# fit은 전처리와 모델을 모두 학습 세트로만 배운다
logit.fit(X_train, y_train)
# 고르는 동안은 검증 세트로만 채점한다. score는 정확도
print("기준선:", round(baseline.score(X_valid, y_valid), 3))
print("로지스틱 회귀:", round(logit.score(X_valid, y_valid), 3))
