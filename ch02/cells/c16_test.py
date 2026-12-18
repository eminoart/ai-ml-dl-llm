import datetime

import sklearn
from review_kit import make_tree, pick_depth, save_scores, score_table

# PageValues를 뺀 판도 깊이·임곗값을 검증 세트로 고른다
no_pv = X_train.columns.drop("PageValues")
depth_np, cut_np, _ = pick_depth(
    X_train, y_train, X_valid, y_valid, columns=no_pv, show=False)
print(f"PageValues 뺀 판: 깊이 {depth_np}, 임곗값 {cut_np:.2f}")
tree_np = make_tree(no_pv, depth_np).fit(X_train, y_train)
# 테스트 세트는 여기서 한 번만 쓴다
models = {"기준선": baseline, "트리·PageValues 넣음": tree,
          "트리·PageValues 뺌": tree_np}
cuts = dict(zip(list(models)[1:], [tree_cut, cut_np]))
final = score_table(models, X_test, y_test, cuts)
print("실행일", datetime.date.today(), "· scikit-learn",
      sklearn.__version__)
final.insert(1, "깊이", ["-", best_depth, depth_np])
save_scores(final, "ch02-scores")
