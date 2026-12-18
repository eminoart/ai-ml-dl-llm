from review_kit import make_tree, pick_depth, score_table

# 틀린 방법: 깊이와 임곗값을 테스트 세트로 고른다
bad_depth, bad_cut, _ = pick_depth(
    X_train, y_train, X_test, y_test, name="테스트", show=False)
bad_tree = make_tree(X_train.columns, bad_depth).fit(X_train, y_train)
# 두 방법으로 고른 트리를 같은 테스트 세트로 채점해 나란히 본다
models = {f"테스트로 고름(깊이 {bad_depth})": bad_tree,
          f"검증으로 고름(깊이 {best_depth})": tree}
cuts = dict(zip(models, [bad_cut, tree_cut]))
wrong = score_table(models, X_test, y_test, cuts)
