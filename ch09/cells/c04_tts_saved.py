# c04_tts_saved
from review_kit.speech import play, read_back, read_sounds

# 책이 저장한 합성 음성(AI가 만든 소리): ARS 안내 6문장 × 두 모델
lines = pd.Series(config.ARS_LINES)
tts_names = {"supertonic": "Supertonic 3", "gemini": "제미나이 TTS"}
for model, name in tts_names.items():
    y, rate = read_sounds(model)["03"]
    print(f"{name} · 03번 문장 · {len(y) / rate:.1f}초 · {rate:,}Hz")
    play(y, rate)  # 코랩에서는 재생 단추가 보인다
# 되돌려 받아쓰기: 합성 음성을 whisper-small로 다시 받아써 원문과 비교
back = read_back()
for model, name in tts_names.items():
    heard = back[back["model"] == model].set_index("id")["text"]
    table = cer_table(lines, heard, config.CER_MAIN)
    print(f"{name}: 되돌려 받아쓰기 CER {total_cer(table):.1f}% "
          f"(정규화 후, {len(table)}문장)")
    for line_id in table.index[table["edits"] > 0]:
        print(f"  {line_id}번: {heard[line_id].strip()}")
