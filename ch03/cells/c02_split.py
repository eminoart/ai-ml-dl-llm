from review_kit import load_split

# 2장과 같은 분할. 고객사 답이 오기 전이라 PageValues도 뺀 판으로 간다
train, valid, test = load_split(keep_page_values=False)
# 정답 열(Revenue)을 떼어 문제(X)와 정답(y)으로 나눈다
X_train, y_train = train.drop(columns="Revenue"), train["Revenue"]
X_valid, y_valid = valid.drop(columns="Revenue"), valid["Revenue"]
X_test, y_test = test.drop(columns="Revenue"), test["Revenue"]
print("문제 열 수:", X_train.shape[1])
