import pandas as pd
from review_kit import token_cost, wafer_scores

# 고른 방식으로 세 번 물은 저장 응답(220장 × 3회)
answers = wafer_predict(maps, llm_rows, shots, cache="ch05-test",
                        runs=3)
y200, rows = y[test_200], []
for run, part in answers.groupby("run"):
    part = part.set_index("id").loc[test_200]  # 200장 표본만 채점
    rows.append({"회차": run, **wafer_scores(y200, part["pred"]),
                 "형식 깨짐": int((~part["ok"]).sum()),
                 "호출 시간(초)": round(part["seconds"].sum())})
llm_runs = pd.DataFrame(rows).round(6)  # 표·판정에 같은 자릿수
print(llm_runs.to_string(index=False, float_format="{:.3f}".format))
# 같은 200장을 4장 손 특징·작은 CNN 세 번으로도 채점한다
same = {"손 특징": hand.predict(feats.iloc[test_200])}
for seed, model in cnn_runs.items():
    same[f"CNN seed {seed}"] = model.predict(maps[test_200])
for name, pred in same.items():
    print(f"같은 200장 {name}: 결함 8종 평균 재현율 "
          f"{defect_recall(y200, pred):.3f}")
tokens_in, tokens_out, dollars = token_cost(answers)
print(f"호출 {answers['tries'].sum()}번 · 입력 토큰 {tokens_in:,} · "
      f"출력 토큰 {tokens_out:,} · 유료 단가로 계산 ${dollars:.2f}")
