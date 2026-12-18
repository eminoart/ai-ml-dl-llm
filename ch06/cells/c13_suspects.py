from review_kit import mask, side_conflicts, suspect_reviews

# 규칙 ②: 같은 글인데 별점 쪽이 다른 글(나누기 전 전체 리뷰)
conflict = side_conflicts(reviews)
print(f"규칙 ② 같은 글 다른 별점 쪽: {int(conflict.sum())}줄(글 "
      f"{reviews.loc[conflict, 'text'].nunique()}개) · 나누기 전에 "
      "뺐으므로 테스트 세트에는 0건")
# 규칙 ①: 세 단계가 모두 별점과 다른 답이고 형태소 단위 모델이 확신
three = ("단어 목록(형태소 일치)", "띄어쓰기 단위", "형태소 단위")
suspects = suspect_reviews(y_test, {n: preds[n] for n in three}, proba)
to_ok = int((y_test[suspects] == 1).sum())  # 별점은 불만, 셋은 아님
print(f"규칙 ① 의심 {len(suspects):,}건(테스트 {len(y_test):,}건 중): "
      f"별점은 불만인데 셋 다 아님 {to_ok}건, 별점은 아닌데 셋 다 "
      f"불만 {len(suspects) - to_ok}건")
# 의심 리뷰 몇 건(40자 이내, 숫자·영문이 없는 글만): 쪽마다 2건
for label in (1, 0):
    picks = [i for i in suspects if y_test[i] == label and short[i]]
    for i in picks[:2]:
        print(f"  별점 {test['star'].iloc[i]}점 · 불만 확률 "
              f"{proba[i]:.2f} · \"{mask(texts[i])}\"")
# 참고(결정 130): 의심 리뷰를 빼고 다시 채점. 판정은 원래 라벨로
keep = np.ones(len(y_test), dtype=bool)
keep[suspects] = False
print(f"의심 {len(suspects):,}건을 빼면 1,000건당 가정 비용:")
for name, pred in preds.items():
    print(f"  {name} {cost_1000(y_test, pred):,} → "
          f"{cost_1000(y_test[keep], pred[keep]):,}원")
