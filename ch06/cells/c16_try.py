from review_kit import cost_1000, pick_cut
from review_kit.compare import judge

# 앞 절 셀(c15)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("fold_scores", "check")):
    raise RuntimeError("고쳐 보기는 c15 셀까지 먼저 실행하세요")

# 고쳐 보기: 놓친 불만 한 건을 5,000원 → 10,000원으로 바꾸면?
MISSED = 10_000  # 잘못 올린 리뷰 한 건 1,000원은 그대로
# 다시 배우지 않고 앞 셀의 확률로 다시 채점한다. 가정이 바뀌었으니
# 임곗값은 검증 세트에서 다시 고른다
new_rows = []
for name in ("띄어쓰기 단위", "형태소 단위"):
    cut, _ = pick_cut(y_valid, valid_scores[name], missed=MISSED)
    folds = [cost_1000(y, s >= cut, missed=MISSED)
             for y, s in fold_scores[name]]
    cost = cost_1000(y_test, test_scores[name] >= cut, missed=MISSED)
    new_rows.append({"name": name, "kind": "전통 ML", "short": name,
                     "cost_1000": cost, "low": min(folds),
                     "high": max(folds)})
    print(f"{name}: 임곗값 {cut:.2f} · 1,000건당 {cost:,}원"
          f"(범위 {min(folds):,}~{max(folds):,}원)")
new_check = judge(new_rows[1], new_rows[0])
print(f"놓친 불만 {MISSED:,}원: 형태소 단위 '{new_check['result']}'"
      f" · {MISSED_COMPLAINT:,}원일 때 '{check['result']}'")
