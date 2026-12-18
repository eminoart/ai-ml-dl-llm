"""9장 LLM 저장 응답·합성 음성 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py stt    # 457발화 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py tts    # Gemini TTS 6문장
  python make_llm_saved.py supertonic                # 오픈 TTS(seed 고정)
  GEMINI_API_KEY=... python make_llm_saved.py loop   # 합성 음성을 Gemini로
  python make_llm_saved.py back                      # whisper-small로 받아씀
  python make_llm_saved.py listen 폴더                # 청취용 12개·채점 양식
받아쓰기는 현재 폴더의 data/에 받은 Zeroth 테스트 음성으로 묻는다. saved/
llm/에 없는 건만 실제로 호출해 한 줄씩 더한다(끊겨도 다시 실행하면 이어
감). 9장 호출 상한(config.SPEECH_CALL_LIMIT, 사전 확인 포함)을 넘을 것
같으면 시작하지 않고, 보내는 중에 닿으면 멈춘다(SpeechCallLimitError)
"""
import sys

from review_kit import config, speech
from review_kit.classify import read_cache
from review_kit.llm import find_key

config.KEY_TIER = config.SAVED_TIER


def missing(cache, ids, runs, kind="zero"):
    """저장 응답에 아직 없는 (발화, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(cache)
    return sum((i, kind, run) not in saved
               for i in ids for run in range(1, runs + 1))


def check_limit(planned):
    used = speech.speech_calls_used()
    print(f"지금까지 {used:,}번(사전 확인 포함), 이번 {planned:,}건, "
          f"상한 {config.SPEECH_CALL_LIMIT:,}번")
    if used + planned > config.SPEECH_CALL_LIMIT:
        sys.exit("호출 상한을 넘음: 저자에게 알림")


def make_stt():
    utts, sounds = speech.read_zeroth(speech.fetch_zeroth())
    ids, runs = list(utts["id"]), config.STT_LLM_RUNS
    check_limit(missing("ch09-stt", ids, runs))
    speech.llm_transcribe(ids, runs=runs, save=True,
                          sound=lambda i: sounds[i])


def make_gemini_tts():
    key = find_key()
    records = []
    check_limit(len(config.ARS_LINES))
    for line_id, text in config.ARS_LINES.items():
        data, record = speech.save_call(
            lambda: speech.live_tts(key, line_id, text))
        y, rate = speech_from_wav(data)
        speech.save_sound("gemini", line_id, y, rate)
        records.append(record)
        print(line_id, record["seconds"], record["usage"])
    keep = [r for r in old_log() if r["model"] != config.TTS_MODEL]
    speech.write_tts_log(keep + records)


def make_supertonic():
    sounds, seconds = speech.synth_supertonic(config.ARS_LINES)
    records = []
    for line_id, (y, rate) in sounds.items():
        speech.save_sound("supertonic", line_id, y, rate)
        records.append({"id": line_id, "model": "supertonic-3",
                        "voice": config.SUPERTONIC_VOICE,
                        "seconds": seconds[line_id],
                        "audio_seconds": round(len(y) / rate, 3)})
        print(line_id, seconds[line_id], round(len(y) / rate, 2))
    keep = [r for r in old_log() if r["model"] != "supertonic-3"]
    speech.write_tts_log(records + keep)


# 저장 응답의 kind: 받아쓸 합성 음성(saved/ch09-tts/의 모델 이름)
LOOP_KINDS = {"tts": "gemini", "supertonic": "supertonic"}


def make_loop():
    """합성 음성 6문장을 Gemini로 받아쓴다

    tts: Gemini TTS를 같은 회사 Gemini로(순환 검수 확인)
    supertonic: 다른 회사 소리를 Gemini로(대조군)
    """
    for kind, model in LOOP_KINDS.items():
        sounds = speech.read_sounds(model)
        ids = list(sounds)
        check_limit(missing("ch09-loop", ids, 1, kind=kind))
        speech.llm_transcribe(ids, cache="ch09-loop", save=True,
                              kind=kind,
                              sound=lambda i: speech.to_16k(*sounds[i]))


def make_back():
    """저장한 합성 음성 12개를 whisper-small로 되돌려 받아쓴다

    back.csv가 있으면 덮어쓰지 않고 같은지만 센다(다시 만들 때는 지움)
    """
    import pandas as pd

    asr = speech.load_whisper("whisper-small")
    rows = []
    for model in speech.LISTEN_MODELS:
        said = speech.back_transcribe(asr, speech.read_sounds(model))
        rows += [{"model": model, "id": i, "text": t}
                 for i, t in said.items()]
    speech.keep_back(pd.DataFrame(rows))


def make_listen(folder):
    """저자 청취용: 모델 이름을 가리고 섞은 12개 WAV와 빈 채점 양식"""
    from pathlib import Path

    import soundfile as sf

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sounds = {m: speech.read_sounds(m) for m in speech.LISTEN_MODELS}
    for n, (model, line_id) in enumerate(speech.listen_order(), 1):
        y, rate = sounds[model][line_id]
        sf.write(folder / f"listen-{n:02d}.wav", y, rate)
    rows = ["평가자,파일,자연스러움,알아듣기"]
    rows += [f"{who},{n},," for who in (1, 2) for n in range(1, 13)]
    (folder / "listening.csv").write_text("\n".join(rows) + "\n",
                                          encoding="utf-8")
    print(f"만듦: {folder}(12개 + listening.csv)")


def speech_from_wav(data):
    import io

    import soundfile as sf

    return sf.read(io.BytesIO(data), dtype="float32")


def old_log():
    """합성 기록을 줄마다 그대로(표로 바꾸면 빈 칸이 NaN이 된다)"""
    import json

    path = speech.tts_log_path()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


if __name__ == "__main__" and sys.argv[1] == "listen":
    make_listen(sys.argv[2])
elif __name__ == "__main__":
    {"stt": make_stt, "tts": make_gemini_tts,
     "supertonic": make_supertonic, "loop": make_loop,
     "back": make_back}[sys.argv[1]]()
    print("9장 총 보낸 횟수(사전 확인 포함):", speech.speech_calls_used())
