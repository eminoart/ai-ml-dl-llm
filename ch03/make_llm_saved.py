"""3장 LLM 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py valid   # 검증 100건 × 2방식
  GEMINI_API_KEY=... python make_llm_saved.py test    # 테스트 300건 × 3회
셀(c12~c14)과 같은 함수·같은 표본으로 묻고, saved/llm/에 없는 건만
실제로 호출해 한 줄씩 더한다(중간에 끊겨도 다시 실행하면 이어 감).
아직 저장 안 된 건 수만 더해 호출 상한(LIMIT)을 넘을 것 같으면
시작하지 않는다.
"""
import sys

from review_kit import config, load_split, pick_threshold, total_cost
from review_kit.classify import (llm_predict, pick_examples, read_cache,
                                 row_to_text, stratified_sample)

LIMIT = 1_500  # 결정 E19: 저장 응답을 만드는 호출 상한
config.KEY_TIER = config.SAVED_TIER


def samples():
    train, valid, test = load_split(keep_page_values=False, show=False)
    return (pick_examples(train), stratified_sample(valid, 100),
            stratified_sample(test, 300))


def used_calls():
    """지금까지 저장한 응답의 보낸 횟수 합(다시 묻기 포함)"""
    return sum(item.get("tries", 1)
               for cache in ("ch03-valid", "ch03-test")
               for item in read_cache(cache).values())


def missing(cache, ids, kinds, runs=1):
    """저장 응답에 아직 없는 (행, 방식, 회차) 수 = 이번에 물을 건수"""
    saved = read_cache(cache)
    return sum((int(row_id), kind, run) not in saved
               for row_id in ids for kind in kinds
               for run in range(1, runs + 1))


def check_budget(planned):
    used = used_calls()
    print(f"지금까지 {used}번, 이번 {planned}건(형식이 깨지면 한 번 더)")
    if used + planned > LIMIT:
        sys.exit("호출 상한을 넘음: 표본을 줄이고 저자에게 알림")


def valid_cost(table, y):
    cut, _ = pick_threshold(y, table["buy_prob"].fillna(0).to_numpy(),
                            show=False)
    sent = table["buy_prob"].fillna(0).to_numpy() >= cut
    return total_cost(y, sent), cut


def main(stage):
    examples, valid_100, test_300 = samples()
    if stage == "valid":
        check_budget(missing("ch03-valid", valid_100.index,
                             ("zero", "few")))
        texts = valid_100.apply(row_to_text, axis=1)
        llm_predict(texts, cache="ch03-valid", save=True)
        llm_predict(texts, examples, cache="ch03-valid", save=True)
    elif stage == "test":
        texts = valid_100.apply(row_to_text, axis=1)
        y = valid_100["Revenue"].to_numpy()
        zero = valid_cost(llm_predict(texts, cache="ch03-valid"), y)
        few = valid_cost(llm_predict(texts, examples, cache="ch03-valid"),
                         y)
        print("검증 100건 가정 비용 zero", zero, "few", few)
        chosen = None if zero[0] <= few[0] else examples
        kind = "zero" if chosen is None else "few"
        check_budget(missing("ch03-test", test_300.index, (kind,), 3))
        texts = test_300.apply(row_to_text, axis=1)
        llm_predict(texts, chosen, cache="ch03-test", runs=3, save=True)
    print("총 보낸 횟수:", used_calls())


if __name__ == "__main__":
    main(sys.argv[1])
