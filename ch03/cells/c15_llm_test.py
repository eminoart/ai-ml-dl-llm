# llm_predict·shots·llm_cuts·chosen은 c13에서 불러오거나 만든 것
# (shots는 고른 방식의 예시, zero-shot이면 None)
# tries는 답 한 건에 보낸 횟수(형식이 깨지면 한 번 더 물음)
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score
from review_kit import per_1000, token_cost

texts_300 = test_300.apply(row_to_text, axis=1)
y300 = test_300["Revenue"].to_numpy()
# 같은 설정으로 세 번 물은 저장 응답. 임곗값은 검증 100건에서 고른 값
answers = llm_predict(texts_300, shots, cache="ch03-test", runs=3)
llm_cut, rows = llm_cuts[chosen], []
for run, part in answers.groupby("run"):
    prob = part["buy_prob"].fillna(0).to_numpy()
    cost = total_cost(y300, prob >= llm_cut)
    rows.append({"회차": run, "가정 비용(원)": cost,
                 "1,000건당(원)": per_1000(cost, len(part)),
                 "PR-AUC": average_precision_score(y300, prob),
                 "재현율": recall_score(y300, prob >= llm_cut),
                 "형식 깨짐": int((~part["ok"]).sum()),
                 "호출 시간(초)": round(part["seconds"].sum())})
llm_runs = pd.DataFrame(rows)
won = {"가정 비용(원)": "{:,}".format, "1,000건당(원)": "{:,}".format}
print(llm_runs.round(3).to_string(index=False, formatters=won))
mid_run = llm_runs.sort_values("가정 비용(원)")["회차"].iloc[1]
tokens_in, tokens_out, dollars = token_cost(answers)
print(f"가운데 회차 {mid_run} · 호출 {answers['tries'].sum()}번 · "
      f"입력 토큰 {tokens_in:,} · 출력 토큰 {tokens_out:,} · "
      f"유료 단가 환산 ${dollars:.3f}")
