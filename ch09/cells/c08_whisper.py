# c08_whisper
# 검증 PC(CPU 4코어): 모델 받기 약 1.1GB, 받아쓰기 tiny 약 9분 ·
# small 약 40~45분. USE_SAVED = True면 받아쓰기는 저장본을 읽는다(몇 초)
from review_kit.compare import seconds_text
from review_kit.speech import (keep_stt, load_whisper,
                               realtime_factor, transcribe)

USE_SAVED = False  # True: 457발화 받아쓰기 대신 책의 저장본

audio_seconds = utts.set_index("id")["seconds"]
asrs, stt_runs = {}, {}
for name, (repo, revision) in config.STT_MODELS.items():
    # 커밋을 고정해 받는다(처음엔 받기 시간이 더 든다)
    asrs[name] = load_whisper(name)
    if USE_SAVED:
        stt_runs[name] = load_stt(name)
        print(f"{name}: 저장본을 읽었습니다(시간은 저장 당시 값)")
    else:
        stt_runs[name] = transcribe(asrs[name], sounds)
        keep_stt(name, stt_runs[name])
    took = stt_runs[name]["seconds"]
    rtf = realtime_factor(took, audio_seconds[took.index])
    print(f"{name}@{revision[:7]}: {len(took):,}발화 "
          f"{seconds_text(took.sum())} · 실시간 배율 {rtf:.2f}"
          "(1보다 작으면 말하는 속도보다 빠름)")
