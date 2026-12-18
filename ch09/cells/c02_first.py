# c02_first
import pandas as pd
from review_kit import cer_plot, config, use_korean_font
from review_kit.report import show
from review_kit.speech import (cer_table, field_rate, level_rows,
                               llm_transcribe, load_stt, read_utts,
                               run_cers, run_texts, speaker_parts,
                               total_cer)

use_korean_font()  # 그림의 한글이 보이게
# 책이 저장한 발화 표: id·화자·길이·정답 글(음성은 들어 있지 않음)
utts = read_utts()
refs = utts.set_index("id")["text"]
print(f"공개 음성 {len(utts):,}발화 · 화자 {utts['speaker'].nunique()}"
      f"명 · {utts['seconds'].sum() / 60:.0f}분(Zeroth-Korean 테스트)")
# 결과 먼저: 책이 저장한 세 방법의 받아쓰기
hyps = {name: load_stt(name)["text"] for name in config.STT_MODELS}
llm_stt = llm_transcribe(list(refs.index), runs=config.STT_LLM_RUNS)
# 제미나이는 3회 중 CER(정규화 후)이 가운데인 회차를 대표로 쓴다
llm_cers, middle = run_cers(llm_stt, refs, config.CER_MAIN)
llm_name = f"제미나이({middle}회차)"
hyps[llm_name] = run_texts(llm_stt, middle)
show(pd.DataFrame([{
    "방법": name,
    "CER 정규화 전": f"{total_cer(cer_table(refs, h, 'raw')):.1f}%",
    "CER 정규화 후": f"{total_cer(cer_table(refs, h, 'basic')):.1f}%",
    "숫자 칸 맞힘": "{}/{}".format(*field_rate(refs, h))}
    for name, h in hyps.items()]))
# 그림: 정규화 단계마다 CER, 검은 선은 화자 2명씩 5조각의 범위
parts = speaker_parts(utts)
levels = pd.DataFrame([row for name, h in hyps.items()
                       for row in level_rows(name, refs, h, parts)])
cer_plot(levels, "받아쓰기 글자 오류율: 무엇을 지우고 세느냐에 따라")
