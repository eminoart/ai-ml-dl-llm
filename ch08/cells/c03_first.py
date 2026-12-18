import pandas as pd
from review_kit import config
from review_kit.audio import (ars_sample, llm_audio, llm_choice,
                              load_audio_run, read_samples, run_choice)
from review_kit.report import show

# 책이 저장한 표본 표: 녹음 id·갈래·화자·세트(소리는 들어 있지 않음)
samples = read_samples()
labels = samples.set_index("id")["label"]
test_ids = list(samples.loc[samples["split"] == "테스트", "id"])
print(f"테스트 {len(test_ids):,}건: yes 40 · no 40 · 모르는 말 15 · "
      "무음 5%(ARS 대답 비율, 책의 가정)")
# 결과 먼저: 책이 저장한 세 방법의 결과로 거절 임곗값을 고른다.
# 임곗값은 검증 세트에서 1,000건당 가정 비용이 가장 낮은 값
saved_runs = {key: load_audio_run(key) for key in ("mfcc", "w2v")}
choices = {run.name: run_choice(run, labels)
           for run in saved_runs.values()}
# LLM: 검증 200건(임곗값 고르기)과 테스트 1,000건 × 3회의 저장 응답
valid_200 = ars_sample(samples[samples["split"] == "검증"],
                       config.AUDIO_LLM_VALID_ROWS)
llm_valid = llm_audio(list(valid_200["id"]), cache="ch08-valid")
llm_test = llm_audio(test_ids, cache="ch08-test",
                     runs=config.AUDIO_LLM_RUNS)
llm = llm_choice(llm_valid, llm_test, labels)
choices[f"LLM(제미나이, {llm['middle']}회차)"] = llm
show(pd.DataFrame([{
    "방법": name, "임곗값": f"{c['cut']:.2f}",
    "1,000건당 가정 비용": f"{c['cost']:,}",
    "넘김 비율": f"{c['넘김']:.1%}", "잘못 알아들음": f"{c['잘못']:.1%}"}
    for name, c in choices.items()]))
print(f"모두 상담원에게 넘기면(지금 운영): 1,000건당 "
      f"{config.HANDOVER_COST * 1000:,}원")
