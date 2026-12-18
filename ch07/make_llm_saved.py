"""7장 LLM 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py valid  # 검증 200건 × 2방식
  GEMINI_API_KEY=... python make_llm_saved.py test   # 테스트 1,000건 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py hard   # 어려운 리뷰 × 3회
리뷰 파일 폴더는 환경 변수 REVIEW_DIR(없으면 ./data). 셀(c03·c14)과
같은 함수·같은 표본으로 묻고, saved/llm/에 없는 건만 실제로 호출해 한
줄씩 더한다(끊기거나 한도 초과로 멈춰도 다시 실행하면 이어 감).
7장 호출 상한(config.LLM_CALL_LIMIT, 사전 확인 2번 포함)을 넘을 것
같으면 시작하지 않고, 보내는 중에 닿으면 멈춘다(CallLimitError)
"""
import os
import sys
from pathlib import Path

import pandas as pd

from review_kit import config
from review_kit.classify import read_cache
from review_kit.review_llm import (calls_used, few_examples, llm_reviews,
                                   pick_kind)
from review_kit.sample import hard_reviews, same_split, sample_reviews
from review_kit.sentiment import cost_1000
from review_kit.text import drop_duplicates, load_reviews, split_reviews

config.KEY_TIER = config.SAVED_TIER


def samples():
    """셀 c02·c03·c14와 같은 나누기·같은 표본"""
    folder = Path(os.environ.get("REVIEW_DIR", "data"))
    clean = drop_duplicates(load_reviews(folder))
    train, valid, test = split_reviews(clean)
    preds6 = same_split(test, pd.read_csv(
        config.SAVED_DIR / "ch06-test-preds.csv.gz"))
    by_row = lambda df: df.set_index("row")["text"]  # noqa: E731
    return {
        "valid": by_row(sample_reviews(valid, config.LLM_VALID_ROWS)),
        "test": by_row(sample_reviews(test, config.LLM_TEST_ROWS)),
        "hard": by_row(hard_reviews(test, preds6["morph_proba"])),
        "examples": few_examples(train),
        "y": clean.set_index("row")["label"],
    }


def missing(cache, texts, kind, runs=1):
    """저장 응답에 아직 없는 (리뷰, 방식, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(cache)
    return sum((int(i), kind, run) not in saved
               for i in texts.index for run in range(1, runs + 1))


def check_budget(planned):
    used = calls_used()
    print(f"지금까지 {used:,}번(사전 확인 포함), 이번 {planned:,}건, "
          f"상한 {config.LLM_CALL_LIMIT:,}번")
    if used + planned > config.LLM_CALL_LIMIT:
        sys.exit("호출 상한을 넘음: 표본을 줄이고 저자에게 알림")


def chosen_kind(s):
    """검증 200건 가정 비용이 낮은 방식"""
    y = s["y"].loc[s["valid"].index].to_numpy()
    costs = {}
    for kind, shots in (("zero", None), ("few", s["examples"])):
        answers = llm_reviews(s["valid"], shots, cache="ch07-valid")
        costs[kind] = cost_1000(y, answers["pred"].to_numpy())
    print("검증 200건 1,000건당:", costs)
    return pick_kind(costs)


def ask(s, texts, kind, cache, runs=1):
    shots = None if kind == "zero" else s["examples"]
    check_budget(missing(cache, texts, kind, runs))
    llm_reviews(texts, shots, cache=cache, runs=runs, save=True)


def main(stage):
    import httpx
    from google.genai import errors

    s = samples()
    try:
        if stage == "valid":
            ask(s, s["valid"], "zero", "ch07-valid")
            ask(s, s["valid"], "few", "ch07-valid")
        elif stage == "test":
            ask(s, s["test"], chosen_kind(s), "ch07-test",
                runs=config.LLM_RUNS)
        elif stage == "hard":
            ask(s, s["hard"], chosen_kind(s), "ch07-test",
                runs=config.LLM_RUNS)
    except (errors.APIError, httpx.TimeoutException) as error:
        print(f"{type(error).__name__}가 이어져 멈춤: 나중에 같은 "
              "명령으로 이어 가기(받은 응답은 저장돼 있음)")
    print("7장 총 보낸 횟수(사전 확인 포함):", calls_used())


if __name__ == "__main__":
    main(sys.argv[1])
