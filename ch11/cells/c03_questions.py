# c03_questions
from kiwipiepy import Kiwi

# 질문 100개: 예시 20(방법을 다듬는 데만) · 채점 80(채점에만)
questions = rt.load_questions()
shown = rt.load_questions(split="예시")
tests = rt.load_questions(split="채점")
counts = pd.DataFrame({"예시": rt.type_counts(shown),
                       "채점": rt.type_counts(tests)})
show(counts.rename_axis("유형").reset_index())
# 함정: 어느 방법에 불리하게 만든 질문인가(채점 80 안)
traps = pd.Series([q["trap"] or "없음" for q in tests]).value_counts()
show(traps.rename("문항").rename_axis("불리한 쪽").reset_index())
# 질문 낱말 가운데 정답 문단(문서 제목 포함)에도 있는 비율
kiwi = Kiwi()
passages = rt.split_passages(docs)
overlap = pd.DataFrame([
    {"유형": q["type"],
     "겹침": rt.word_overlap(q, passages, kiwi, with_title=True)}
    for q in questions if q["type"] != "답 없음"])
show(overlap.groupby("유형", sort=False)["겹침"].mean().round(2)
     .reset_index())
