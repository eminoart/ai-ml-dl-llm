from review_kit import load_split

# 1장과 같은 함수·seed로 다시 나누고, 책이 만든 열을 세 세트에서 뺀다
train, valid, test = load_split()
# 정답 열(Revenue)을 떼어 문제(X)와 정답(y)으로 나눈다
X_train, y_train = train.drop(columns="Revenue"), train["Revenue"]
X_valid, y_valid = valid.drop(columns="Revenue"), valid["Revenue"]
X_test, y_test = test.drop(columns="Revenue"), test["Revenue"]
print("문제 열 수:", X_train.shape[1])
