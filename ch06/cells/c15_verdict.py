from review_kit import (bootstrap_diff, close_limit, is_close, is_win,
                        one_sample_step, record_verdict)
from review_kit.compare import judge, reason_text
from review_kit.score import row_costs

# 판정 규칙(결정 118): 형태소 단위가 띄어쓰기 단위를 흔들림 범위를
# 넘어 이겨야 '형태소 분석이 필요'. 이긴 쪽이 3부 기준선이 된다
by_short = {row.get("short"): row for row in rows}
space_row = by_short["띄어쓰기 단위"]
morph_row = by_short["형태소 단위"]
check = judge(morph_row, space_row)
need = is_win(check)
base_row = morph_row if need else space_row
if need:
    how = "흔들림 범위를 넘어 나아져 씁니다"
elif check["result"] == "흔들림 안":
    how = "흔들림 범위 안이라 이 데이터에서는 필요 없습니다"
else:
    how = "띄어쓰기 단위보다 나빠 쓰지 않습니다"
verdict = (f"불만 리뷰 고르기의 3부 기준선은 {base_row['short']} "
           f"단어 빈도 모델입니다. 형태소 분석은 {how}. 1,000건당 "
           f"가정 비용: 띄어쓰기 단위 {space_row['cost_1000']:,}원"
           f"(흔들림 {space_row['low']:,}~{space_row['high']:,}원). "
           f"형태소 단위 {morph_row['cost_1000']:,}원은 "
           f"{reason_text(check)}이라 '{check['result']}'입니다. "
           "딥러닝·LLM은 이 줄을 넘어야 씁니다(7장).")
print(verdict)
# 아슬아슬 문턱(결정 131, 6장부터): 폭의 10%와 한 건 값의 2배 중 큰 값
step = one_sample_step(y_test, worst=max(REVIEW_COST,
                                         MISSED_COMPLAINT))
width = space_row["high"] - space_row["low"]
old_rule = is_close(check, space_row)  # 5장까지의 문턱(폭의 10%)
same = is_close(check, space_row, step=step) == old_rule
print(f"아슬아슬 문턱 {close_limit(width, step=step):,.0f}원(폭의 10% "
      f"{0.1 * width:,.0f}원, 한 건 값의 2배 {2 * step:,.0f}원 중 큰 "
      f"값) · 5장까지 규칙과 결과 같음: {same}")
# 보조(결정 120): 아슬아슬할 때만 짝지은 부트스트랩 구간
if is_close(check, space_row, step=step):
    costs = [row_costs(y_test, preds[n], REVIEW_COST, MISSED_COMPLAINT)
             for n in ("형태소 단위", "띄어쓰기 단위")]
    check["bootstrap"] = boot = bootstrap_diff(*costs)
    print(f"형태소 − 띄어쓰기(같은 테스트 리뷰 다시 뽑기 "
          f"{boot['n']:,}번): 차이 95% 구간 {boot['low']:+,}~"
          f"{boot['high']:+,}원, 형태소가 더 쌀 비율 "
          f"{boot['a_cheaper']:.0%}")
else:
    print("아슬아슬하지 않아 부트스트랩 생략")
record_verdict(
    3, 6, compare, verdict, "7장에서(3부 최종 판정과 함께)",
    models={"전통 ML": f"{base_row['name']}", "딥러닝": "7장에서",
            "LLM": "7장에서"},
    task="상품 리뷰에서 불만 리뷰 고르기",
    data=f"bab2min 네이버 쇼핑 리뷰, 중복 정리 {len(clean):,}건, "
         "60/20/20 층화",
    checks=[check], stage="중간",
    assumptions={"3부 기준선": base_row["name"],
                 "불만": "별점 1~2점(4~5점은 불만 아님, 3점 0건)",
                 "잘못 올린 리뷰": REVIEW_COST,
                 "놓친 불만": MISSED_COMPLAINT,
                 "불만 비율": "50%(배포처가 맞춘 값)",
                 "형태소 분석": f"kiwipiepy {kiwi_version}, 전체 품사",
                 "아슬아슬 문턱": "max(폭의 10%, 한 건 값의 2배)",
                 "라벨": "원래 라벨로 채점(의심 리뷰는 참고 줄)"},
    packages=("scikit-learn", "kiwipiepy", "kiwipiepy_model"))
print("1~3줄째: 3·4·5장 판정(저장소 기본값)")
