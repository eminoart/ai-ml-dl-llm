from review_kit import importance_plot, near_zero_share
from review_kit import top_column_counts

# LLM이 근거로 든 열(top_columns)을 세어 순열 중요도 옆에 둔다
cited = top_column_counts(middle["top_columns"], X_valid.columns)
importance_plot(perm, cited, "순열 중요도(전통 ML 대표, 검증 세트)",
                "LLM 답에서 근거로 든 비율(테스트 300건)")
mentions = middle["top_columns"].explode()
top5 = perm.nlargest(5).index
print(f"근거로 든 열 중 순열 중요도 상위 5열: "
      f"{mentions.isin(top5).mean():.1%}")
share, weak = near_zero_share(middle["top_columns"], perm)
print(f"순열 중요도 0.005 미만 열({', '.join(weak)})을")
print(f"  근거로 든 답: {share:.1%}")
# 이유 문장 원문 세 개(확신도가 가장 높은 답부터)
for _, row in middle.nlargest(3, "buy_prob").iterrows():
    print(f"- {row['buy_prob']:.2f} {row['reason']}")
