"""11장 제미나이 저장 응답 만들기(저자용, 독자는 실행하지 않는다)

  GEMINI_API_KEY=... python make_llm_saved.py triples      # 문단 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py free         # enum 없이 1회
  GEMINI_API_KEY=... python make_llm_saved.py tune 1       # 예시 20문항
  GEMINI_API_KEY=... python make_llm_saved.py answers bm25 # 채점 80 × 3회
  GEMINI_API_KEY=... python make_llm_saved.py leak         # 누수 판 1회
answers 종류: closed(검색 없이)·bm25·vector·graph·full(문서 전부).
찾은 문단은 saved/ch11-search.csv(make_saved.py search)를 쓴다.
저장 응답에 없는 것만 묻고 한 줄씩 더한다(끊겨도 다시 실행하면 이어
감). 재시도까지 센 호출이 STOP_AT에 닿으면 멈춘다(E46). 키 값은
출력하지도 저장하지도 않는다
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from review_kit import config
from review_kit import retrieval as rt
from review_kit.classify import append_cache, read_cache
from review_kit.llm import find_key
from review_kit.speech import gemini_client
from review_kit.vision import worth_retry

config.KEY_TIER = config.SAVED_TIER
STOP_AT = 2_300  # 넘기 전에 멈추고 저자에게 알림(E46, 상한 2,500)
WORKERS = 8
TUNE_CACHE = "ch11-tune"  # 예시 20문항으로 프롬프트를 정한 기록
def send_one(client, job, cache, lock):
    """한 건을 보내고(실패하면 쉬고 다시) 저장 응답에 더한다"""
    from google.genai import errors
    import httpx

    ids, prompt, schema = job
    for wait in range(4):
        rt.count_rag_call(limit=STOP_AT)
        try:
            record = rt.live_record(client, ids, prompt, schema)
            break
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == 3:
                raise
            print(f"{type(error).__name__}: 30초 쉬고 다시 보냄", ids)
            time.sleep(30)
    with lock:
        append_cache(cache, record)


def ask_many(jobs, cache):
    saved = read_cache(cache)
    todo = [job for job in jobs if job[0] not in saved]
    used = rt.rag_calls_used()
    print(f"지금까지 {used}번, 이번 {len(todo)}건, 멈춤 {STOP_AT}번")
    if used + len(todo) > STOP_AT:
        sys.exit("멈춤 기준을 넘음: 저자에게 알림")
    key = find_key()
    if not key:
        sys.exit("키 없음")
    client, lock = gemini_client(key), threading.Lock()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda j: send_one(client, j, cache, lock), todo))
    print("11장 총 보낸 횟수:", rt.rag_calls_used())


def passages():
    return rt.split_passages(rt.load_docs())


def triple_jobs(kind, runs, keep=None):
    fixed = kind == "enum"
    return [((p["id"], kind, run), rt.extract_prompt(p),
             rt.triple_schema(fixed))
            for run in range(1, runs + 1) for p in passages()
            if keep is None or p["id"] in keep]


def answer_jobs(method, questions, runs, kind=None, head=None):
    found = None
    if method != "closed" and method != "full":
        graph_run = 1
        if method == "graph":  # 대표 그래프(E22)
            graph_run = rt.pick_graph_run(rt.load_questions(split="채점"))
        found = rt.read_search(method, graph_run,
                               [q["id"] for q in questions])
    given = rt.contexts(method, questions, passages(), found)
    return [((q["id"], kind or method, run),
             rt.answer_prompt(q, given[q["id"]], head), None)
            for run in range(1, runs + 1) for q in questions]


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "triples":
        ask_many(triple_jobs("enum", config.RAG_RUNS), rt.TRIPLE_CACHE)
    elif what == "free":
        ask_many(triple_jobs("free", 1, rt.FREE_IDS), rt.TRIPLE_CACHE)
    elif what == "tune":
        shown = rt.load_questions(split="예시")
        jobs = []
        for method in ("closed", "bm25", "vector", "graph", "full"):
            jobs += answer_jobs(method, shown, 1,
                                kind=f"{method}-t{sys.argv[2]}")
        ask_many(jobs, TUNE_CACHE)
    elif what == "answers":
        tests = rt.load_questions(split="채점")
        ask_many(answer_jobs(sys.argv[2], tests, config.RAG_RUNS),
                 rt.ANSWER_CACHE)
    elif what == "leak":
        tests = rt.load_questions(split="채점")
        ask_many(answer_jobs("bm25", tests, 1, kind="leak",
                             head=rt.LEAK_HEAD), rt.ANSWER_CACHE)
