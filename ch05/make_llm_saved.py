"""5장 LLM 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py valid  # 검증 90장 × 2방식
  GEMINI_API_KEY=... python make_llm_saved.py test   # 테스트 220장 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py extra  # 순서·새 불량 참고
맵은 4장 캐시(wm811k-32.npz)에서 읽는다. 캐시 폴더는 환경 변수
WAFER_DIR(없으면 ./data). 셀(c04~c09·c15)과 같은 함수·같은 표본으로
묻고, saved/llm/에 없는 건만 실제로 호출해 한 줄씩 더한다(중간에
끊기거나 한도 초과로 멈춰도 다시 실행하면 이어 감). 아직 저장 안 된
건 수를 더해 호출 상한(config.WAFER_CALL_LIMIT)을 넘으면 시작하지 않는다
"""
import os
import sys

import numpy as np

from review_kit import (CLASSES, class_rows, config, defect_recall,
                        group_split, load_wafers, thin_normal,
                        wafer_predict)
from review_kit.classify import read_cache
from review_kit.vision import worth_retry

CACHES = ("ch05-valid", "ch05-test")
config.KEY_TIER = config.SAVED_TIER


def samples():
    """셀 c02·c04와 같은 나누기·같은 표본"""
    folder = os.environ.get("WAFER_DIR", "data")
    maps, info = load_wafers(cache=folder)
    y, lots = info["label"].to_numpy(), info["lotName"].to_numpy()
    train_rows, valid_rows, test_rows = group_split(y, lots)
    train_rows = thin_normal(train_rows, y, 0.25)
    sizes = {0: 40, **dict.fromkeys(range(1, 9), 20)}
    test_200 = class_rows(y, test_rows, sizes)
    donut_40 = class_rows(y, test_rows, {2: 40})
    example_rows = class_rows(y, train_rows, dict.fromkeys(range(9), 1))
    return {
        "maps": maps, "y": y, "test_200": test_200,
        "llm_rows": np.union1d(test_200, donut_40),
        "donut_40": donut_40,
        "scratch_20": test_200[y[test_200] == 7],
        "valid_90": class_rows(y, valid_rows, dict.fromkeys(range(9), 10)),
        "order_40": class_rows(y, test_200, {
            0: 8, **dict.fromkeys(range(1, 9), 4)}),
        "examples": [(CLASSES[y[r]], maps[r]) for r in example_rows],
    }


def used_calls():
    """지금까지 저장한 응답의 보낸 횟수 합"""
    return sum(item.get("tries", 1) for cache in CACHES
               for item in read_cache(cache).values())


def missing(cache, ids, kind, runs=1):
    """저장 응답에 아직 없는 (맵, 방식, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(cache)
    return sum((int(i), kind, run) not in saved
               for i in ids for run in range(1, runs + 1))


def check_budget(planned):
    used = used_calls()
    print(f"지금까지 {used}번, 이번 {planned}건")
    if used + planned > config.WAFER_CALL_LIMIT:
        sys.exit("호출 상한을 넘음: 표본을 줄이고 저자에게 알림")


def chosen_kind(s):
    """검증 90장 결함 8종 평균 재현율이 높은 방식(같으면 zero)"""
    y90 = s["y"][s["valid_90"]]
    scores = {}
    for kind, shots in (("zero", None), ("few", s["examples"])):
        answers = wafer_predict(s["maps"], s["valid_90"], shots,
                                cache="ch05-valid")
        scores[kind] = defect_recall(y90, answers["pred"])
    print("검증 90장:", {k: round(v, 3) for k, v in scores.items()})
    return "few" if scores["few"] > scores["zero"] else "zero"


def ask(s, ids, kind, cache, runs=1):
    shots = {"zero": None, "few": s["examples"],
             "few-reversed": s["examples"][::-1]}[kind]
    check_budget(missing(cache, ids, kind, runs))
    wafer_predict(s["maps"], ids, shots, kind=kind, cache=cache,
                  runs=runs, save=True)


def main(stage):
    import httpx
    from google.genai import errors

    s = samples()
    try:
        if stage == "valid":
            ask(s, s["valid_90"], "zero", "ch05-valid")
            ask(s, s["valid_90"], "few", "ch05-valid")
        elif stage == "test":
            ask(s, s["llm_rows"], chosen_kind(s), "ch05-test", runs=3)
        elif stage == "extra":
            other = "zero" if chosen_kind(s) == "few" else "few"
            ask(s, s["order_40"], "few-reversed", "ch05-test")
            ask(s, np.union1d(s["donut_40"], s["scratch_20"]), other,
                "ch05-test")
    except (errors.APIError, httpx.TimeoutException) as error:
        if not worth_retry(error):
            raise
        print(f"{type(error).__name__}가 이어져 멈춤: 나중에 같은 "
              "명령으로 이어 가기(받은 응답은 저장돼 있음)")
    print("총 보낸 횟수:", used_calls())


if __name__ == "__main__":
    main(sys.argv[1])
