from review_kit import sure_plot
from review_kit.review_llm import sure_table

# 확신도를 믿어도 될까: 3회 답 전체를 확신도 구간으로 나눠 맞힌 비율
sure = sure_table(answers, y_by_row)
show(sure, formatters={"평균 확신도": "{:.3f}".format,
                       "맞힌 비율": "{:.3f}".format})
sure_plot(sure, f"LLM 확신도와 실제로 맞힌 비율(테스트 "
          f"{len(test_1000):,}건 × {LLM_RUNS}회)")
# 형식이 깨진 답: 몇 건이었나(깨진 답은 '올리지 않음'으로 채점)
broken = answers[~answers["ok"]]
print(f"형식 깨짐 {len(broken)}건 / {len(answers):,}건")
