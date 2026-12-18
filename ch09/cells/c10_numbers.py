# c10_numbers
from review_kit.speech import field_hits, number_spans

# 틀리면 안 되는 칸: 정답에 숫자 묶음이 든 발화만 골라 칸째로 채점
spans = refs.map(number_spans)
has_number = spans[spans.str.len() > 0]
print(f"숫자 묶음이 든 발화 {len(has_number)}개 · 숫자 묶음 "
      f"{has_number.str.len().sum()}개(예: {has_number.iloc[0]})")
for name, h in hyps.items():
    hit, total = field_rate(refs, h)
    print(f"{name}: 숫자 칸을 모두 맞힌 발화 {hit}/{total}"
          f"({hit / total:.0%})")
# 제미나이는 부를 때마다 답이 달라진다: 세 회차를 모두 센다
llm_hits = [field_rate(refs, run_texts(llm_stt, run))[0]
            for run in range(1, config.STT_LLM_RUNS + 1)]
print(f"제미나이 세 회차: {' · '.join(map(str, llm_hits))}/{total}"
      f"(범위 {min(llm_hits)}~{max(llm_hits)})")
# CER은 작은데(5% 미만) 숫자를 틀린 발화(세 방법 모두)
found = 0
for name, h in hyps.items():
    table = cer_table(refs, h, config.CER_MAIN)
    for utt_id in has_number.index:
        low = table.loc[utt_id, "edits"] < 0.05 * table.loc[utt_id,
                                                              "chars"]
        if low and not field_hits(refs[utt_id], h[utt_id]):
            found += 1
            print(f"{name}: CER 5% 미만인데 숫자 틀림 "
                  f"{has_number[utt_id]} · {h[utt_id].strip()!r}")
if found == 0:
    print("CER 5% 미만인데 숫자를 틀린 발화: 세 방법 모두 없음")
