from review_kit import make_tree

# 깊이를 정하지 않은 트리는 학습 세트를 다 외울 때까지 자란다
deep = make_tree(X_train.columns).fit(X_train, y_train)
print("학습 세트 정확도:", round(deep.score(X_train, y_train), 3))
print("검증 세트 정확도:", round(deep.score(X_valid, y_valid), 3))
