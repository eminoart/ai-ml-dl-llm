from review_kit import answer_table, pattern_name

# 자신 있게 틀림: 세 번 모두 같은 '틀린' 답을 낸 맵과 이유 문장
votes = answer_table(answers).loc[test_200]
steady = (votes.nunique(axis=1) == 1) & (votes[1] != y200)
print(f"LLM이 세 번 모두 같은 틀린 답: {int(steady.sum())}장"
      f" / 1회차에 틀린 맵 {int((votes[1] != y200).sum())}장")
first_run = answers[answers["run"] == 1].set_index("id")
shown = set()
for i in steady[steady].index:  # 정답 패턴이 겹치지 않게 셋까지
    if y[i] in shown or len(shown) == 3:
        continue
    shown.add(y[i])
    print(f"- 정답 {CLASSES[y[i]]} → {pattern_name(votes.loc[i, 1])}: "
          f"{first_run.loc[i, 'reason']}")
