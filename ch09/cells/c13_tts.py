# c13_tts
# 검증 PC 약 1분: Supertonic 3 첫 실행은 모델 약 404MB를 받는다
from review_kit import tts_mel_plot
from review_kit.speech import (back_transcribe, keep_back,
                               synth_supertonic, to_16k)

# 오픈 모델: Supertonic 3로 ARS 6문장 합성(seed를 고정해 늘 같은 소리)
made, synth_seconds = synth_supertonic(config.ARS_LINES)
print(f"Supertonic 3(목소리 {config.SUPERTONIC_VOICE}): 1문장 합성 "
      f"가운데 {np.median(list(synth_seconds.values())):.2f}초(CPU)")
# 제미나이 TTS는 책이 저장한 합성 음성(키 없이도 들어 볼 수 있게)
voices = {"supertonic": made, "gemini": read_sounds("gemini")}
said = {model: back_transcribe(asrs["whisper-small"], v)
        for model, v in voices.items()}
for model, name in tts_names.items():
    table = cer_table(lines, said[model], config.CER_MAIN)
    print(f"{name}: 되돌려 받아쓰기(whisper-small) CER "
          f"{total_cer(table):.1f}%")
rows = [{"model": m, "id": i, "text": t}
        for m, s in said.items() for i, t in s.items()]
keep_back(pd.DataFrame(rows))
# 순환 검수 주의: 제미나이가 만든 소리를 제미나이로 받아쓰면?
# 대조군으로 Supertonic 소리도 제미나이로 받아쓴다(저장 응답)
loop = {kind: llm_transcribe(list(lines.index), cache="ch09-loop",
                             kind=kind).set_index("id")["text"]
        for kind in ("tts", "supertonic")}
gem_back = read_back().query("model == 'gemini'").set_index("id")
for name, text in (
        ("제미나이 TTS를 whisper-small(다른 회사)로", gem_back["text"]),
        ("제미나이 TTS를 제미나이(같은 회사)로", loop["tts"]),
        ("대조군: Supertonic 3를 제미나이로", loop["supertonic"])):
    table = cer_table(lines, text, config.CER_MAIN)
    print(f"{name} 받아쓰기: CER {total_cer(table):.1f}%")
tts_mel_plot({"Supertonic 3(지금 합성)": to_16k(*made["03"]),
              "제미나이 TTS(저장 음성)": to_16k(*voices["gemini"]["03"])},
             f"같은 문장, 두 합성 음성: {lines['03']}")
