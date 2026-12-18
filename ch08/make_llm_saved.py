"""8장 LLM 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py valid  # 검증 200건 × 1회
  GEMINI_API_KEY=... python make_llm_saved.py test   # 테스트 1,000건 × 3회
녹음은 현재 폴더의 data/speech_commands_v0.02에서 읽는다. 셀(c03)과
같은 표본으로 묻고, saved/llm/에 없는 건만 실제로 호출해 한 줄씩
더한다(끊겨도 다시 실행하면 이어 감). 8장 호출 상한
(config.AUDIO_CALL_LIMIT, 사전 확인 3번 포함)을 넘을 것 같으면 시작하지
않고, 보내는 중에 닿으면 멈춘다(AudioCallLimitError)
"""
import sys

from review_kit import audio, config
from review_kit.classify import read_cache

config.KEY_TIER = config.SAVED_TIER


def llm_ids(samples):
    """셀 c03과 같은 표본: 검증에서 ARS 비율 200건, 테스트 전부"""
    valid = samples[samples["split"] == "검증"]
    pick = audio.ars_sample(valid, config.AUDIO_LLM_VALID_ROWS)
    test = samples.loc[samples["split"] == "테스트", "id"]
    return {"valid": list(pick["id"]), "test": list(test)}


def missing(cache, ids, runs):
    """저장 응답에 아직 없는 (녹음, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(cache)
    return sum((i, "zero", run) not in saved
               for i in ids for run in range(1, runs + 1))


def main(stage):
    import httpx
    from google.genai import errors

    folder = audio.speech_folder()
    ids = llm_ids(audio.read_samples())[stage]
    runs = 1 if stage == "valid" else config.AUDIO_LLM_RUNS
    cache = f"ch08-{stage}"
    planned, used = missing(cache, ids, runs), audio.audio_calls_used()
    print(f"지금까지 {used:,}번(사전 확인 포함), 이번 {planned:,}건, "
          f"상한 {config.AUDIO_CALL_LIMIT:,}번")
    if used + planned > config.AUDIO_CALL_LIMIT:
        sys.exit("호출 상한을 넘음: 표본을 줄이고 저자에게 알림")
    try:
        audio.llm_audio(ids, cache=cache, runs=runs, save=True,
                        sound=lambda i: audio.load_clip(folder, i))
    except (errors.APIError, httpx.TimeoutException) as error:
        print(f"{type(error).__name__}가 이어져 멈춤: 나중에 같은 "
              "명령으로 이어 가기(받은 응답은 저장돼 있음)")
    print("8장 총 보낸 횟수(사전 확인 포함):", audio.audio_calls_used())


if __name__ == "__main__":
    main(sys.argv[1])
