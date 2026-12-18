"""9장 발화 표·Whisper 받아쓰기 저장(저자용, 독자는 실행하지 않는다)

  python make_saved.py utts            # 발화 표(정답 글, 음성 없음)
  python make_saved.py whisper-tiny    # 457발화 받아쓰기(CPU 약 7분)
  python make_saved.py whisper-small   # (CPU 약 32분)
현재 폴더의 data/에 Zeroth 테스트 Parquet을 받는다(약 60MB). 셀 c06·c08이
같은 함수로 다시 만들어 견준다. 저장본이 있으면 덮어쓰지 않는다
"""
import sys

from review_kit import config, speech


def main(what):
    utts, sounds = speech.read_zeroth(speech.fetch_zeroth())
    if what == "utts":
        speech.save_utts(utts)
        return
    asr = speech.load_whisper(what)
    table = speech.transcribe(asr, sounds)
    rtf = speech.realtime_factor(table["seconds"], utts["seconds"])
    print(f"{what}: {table['seconds'].sum():.0f}초 · 실시간 배율 "
          f"{rtf:.3f} · {config.STT_MODELS[what][1][:7]}")
    speech.keep_stt(what, table)


if __name__ == "__main__":
    main(sys.argv[1])
