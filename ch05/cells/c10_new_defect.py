from review_kit import answer_table, catch_up, new_defect_check
from review_kit import recall_of, shots_plot, use_korean_font

# LLM은 다시 배우지 않는다: 같은 저장 응답에서 이 맵만 다시 센다
llm_new = recall_of(answers, new_ids, kind)  # 고른 방식, 3회
others = test_200[y[test_200] != kind]
wrong = (answer_table(answers).loc[others] == kind).sum()
print(f"LLM {chosen} 3회: 재현율 "
      + ", ".join(f"{v:.3f}" for v in llm_new)
      + f" / 잘못 보냄 {', '.join(map(str, wrong))}"
      f"(다른 맵 {len(others)}장 중)")
# 참고: 고르지 않은 방식으로 이 맵만 한 번 물은 저장 응답
other_kind = "few-shot" if shots is None else "zero-shot"
other_shots = examples if shots is None else None
other = wafer_predict(maps, new_ids, other_shots, cache="ch05-test")
other_new = recall_of(other, new_ids, kind)[0]
print(f"LLM {other_kind} 1회: 재현율 {other_new:.3f}")
use_korean_font()  # 그림의 한글이 보이게
# 판정 근거: LLM 3회 범위 대 LLM과 같은 예시 장수의 손 특징
llm_k = 0 if shots is None else 1  # few-shot 예시 9장 중 Donut 1장
new_check = new_defect_check(curve, llm_new, llm_k, f"LLM {chosen}",
                             len(new_ids))
catch = catch_up(curve, new_check["low"])
print(f"같은 {len(new_ids)}장, 예시 {llm_k}장 손 특징 "
      f"{new_check['base_same']:.3f} 대 LLM 3회 {new_check['low']:.3f}"
      f"~{new_check['high']:.3f} → {new_check['result']}")
print("손 특징이 LLM 범위에 닿는 예시:",
      f"{catch}장" if catch is not None else "20장까지 닿지 않음")
shots_plot(curve, {
    f"LLM {chosen}(3회 범위)": (np.median(llm_new), llm_new.min(),
                              llm_new.max()),
    f"LLM {other_kind}(1회)": (other_new, other_new, other_new)},
    NEW_DEFECT, len(new_ids))
