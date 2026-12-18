from review_kit import depth_plot, make_tree, pick_depth

# 깊이 1~15마다 트리를 배우고 검증 세트로 임곗값·가정 비용을 잰다
best_depth, tree_cut, depths = pick_depth(
    X_train, y_train, X_valid, y_valid)
depth_plot(depths, best_depth)
# 고른 깊이로 트리를 다시 만든다(random_state가 같아 결과도 같다)
tree = make_tree(X_train.columns, best_depth).fit(X_train, y_train)
