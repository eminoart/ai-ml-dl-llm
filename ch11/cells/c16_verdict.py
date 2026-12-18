# c16_verdict
import datetime
from review_kit import GEMINI_MODEL, is_win, save_compare
from review_kit.compare import boot_text, topic

# 짧은 길도 이 셀로: 책이 저장한 찾은 문단과 답으로 비교표를 만든다
# (채점 80문항은 score_ids. c06의 ids(100문항)를 덮지 않는다)
score_ids = [q["id"] for q in tests]
graph_run = rt.pick_graph_run(tests)
saved = {"bm25": rt.read_search("bm25", ids=score_ids),
         "vector": rt.read_search("vector", ids=score_ids)}
graph_saved = [rt.read_search("graph", run, score_ids)
               for run in range(1, config.RAG_RUNS + 1)]
saved["graph"] = graph_saved[graph_run - 1]
methods = {"closed": ("검색 없이(제미나이만)", "기준 줄", "-"),
           "bm25": ("키워드 BM25 + 형태소", "전통", "근거 문단"),
           "vector": ("벡터 e5-small", "딥러닝", "근거 문단"),
           "graph": (f"지식그래프({graph_run}회 그래프)", "LLM",
                     "근거 문단 + 개체 경로"),
           "full": ("문서 전부 넣기(판정 밖)", "기준 줄", "-")}
tables, rows = {}, {}
for m, (name, kind, explain) in methods.items():
    tables[m] = rt.method_answers(m, tests, passages, saved.get(m))
    rows[m] = rt.answer_row_of(name, kind, tables[m], explain)
for m in ("bm25", "vector"):
    rows[m]["recall"] = rt.recall_text(tests, [saved[m]])
    rows[m]["full"] = f"{rt.full_recall(tests, saved[m]):.0%}"
rows["graph"]["recall"] = rt.recall_text(tests, graph_saved)
rows["graph"]["full"] = f"{rt.full_recall(tests, saved['graph']):.0%}"
build = rt.extraction_usage(passages, graph_run)
rows["bm25"]["index"] = "형태소 분석(CPU, 몇 초)"
rows["vector"]["index"] = "임베딩(CPU, 수십 초)"
rows["graph"]["index"] = (f"호출 {build['calls']}번 · 약 "
                          f"{build['won']:,.0f}원")
person = {"name": "사람이 전부 직접 찾기(기준선)", "kind": "사람",
          "cost": config.HUMAN_BASELINE, "low": config.HUMAN_BASELINE,
          "high": config.HUMAN_BASELINE, "explain": "사람이 찾은 문서"}
# 짝지은 층별 다시 뽑기(5,000번, seed 42): 같은 질문끼리 비용 차이
strata = rt.strata_of(tests)
costs = {m: rt.question_costs(tables[m], rows[m]["run"])
         for m in methods}
base = rows["bm25"]
base["verdict"] = "11장 기준"
boots = {m: rt.bootstrap_paired(costs[m], costs["bm25"], strata)
         for m in ("vector", "graph", "full")}
checks = {m: rt.judge_rag(rows[m], base, boots[m])
          for m in ("vector", "graph")}
for m, check in checks.items():
    rows[m]["verdict"] = check["result"]
rows["full"]["verdict"] = "판정 밖"
# 사람 기준선과도 견준다(기준선은 고정값이라 다시 뽑지 않는다)
human = rt.human_costs(tests)
all_boots = {m: rt.bootstrap_paired(costs[m], human, strata)
             for m in methods}
all_checks = {m: rt.judge_rag(rows[m], person, all_boots[m])
              for m in methods}
for m, check in all_checks.items():
    rows[m]["vs_all"] = check["result"]
order = ("closed", "bm25", "vector", "graph", "full")
table = rt.rag_table([person] + [rows[m] for m in order])
for m in ("vector", "graph", "full"):
    print(f"{methods[m][0]} − BM25: 층별 다시 뽑기 {boot_text(boots[m])}")
for m in order:
    print(f"{methods[m][0]} − 사람: {boot_text(all_boots[m])}")
print(f"n=채점 질문 {len(tests)}개(" + " · ".join(
    f"{t} {n}" for t, n in rt.type_counts(tests).items())
      + f") · k={config.TOP_K} · 실행 {datetime.date.today()}")
print(f"범위: 답 3회(그래프 재현율은 추출 3회 × 엄격·느슨) · 단가: 모름 "
      f"{config.FIND_COST:,}·오답 {config.BAD_ANSWER_COST:,}·확인 "
      f"{config.CHECK_COST:,}원(책의 가정)")
print(f"모델: {GEMINI_MODEL} · {config.E5_MODEL}"
      f"({config.E5_REVISION[:7]}) · 단가 확인 {config.RAG_PRICE_DATE}"
      f" · 환율 {config.WON_PER_DOLLAR:,}원/달러({config.RATE_DATE})")
month = build["won"] * 1000 / config.MONTH_QUESTIONS
print(f"그래프 만들기 한 번: 호출 {build['calls']}번 · 약 "
      f"{build['won']:,.0f}원 · 월 1회 다시 만들고 월 "
      f"{config.MONTH_QUESTIONS:,}문항이면 1,000문항당 약 {month:,.0f}원"
      "(책의 가정)")
print(f"문서: 책이 만든 가상 회사 문서 {len(docs)}개 · 문단 "
      f"{len(passages)}개 · {sum(len(p['text']) for p in passages):,}자")
rt.cost_bars([rows[m] for m in order], config.HUMAN_BASELINE,
             "채점 질문 80개, 1,000문항당 가정 비용")


def outcome(check):
    """판정 결과를 문장 끝말로"""
    if is_win(check):
        return "흔들림 범위를 넘어 이겨 씁니다"
    if check["result"] == "흔들림 안":
        return "흔들림 범위 안이라 이겼다고 할 수 없습니다"
    return "필요 없습니다(BM25가 범위를 넘어 더 쌈)"


def cost_text(row):
    return f"{row['cost']:,}원(답 3회 {row['low']:,}~{row['high']:,}원)"


graph_line = (
    f"사내 문서 질문(가상 회사 문서)에 지식그래프는 "
    f"{outcome(checks['graph'])}. 1,000문항당 가정 비용 BM25 "
    f"{cost_text(base)} 대 그래프 {cost_text(rows['graph'])}, 다중 홉 "
    f"완전 재현 {base['full']} 대 {rows['graph']['full']}, 그래프 "
    f"만들기 호출 {build['calls']}번, 짝지은 층별 다시 뽑기 "
    f"{boot_text(boots['graph'])}.")
vector_line = (f"벡터 검색(e5-small)은 {outcome(checks['vector'])}. "
               f"{cost_text(rows['vector'])}, "
               f"{boot_text(boots['vector'])}.")
cheap = [methods[m][0] for m in ("bm25", "vector", "graph")
         if is_win(all_checks[m])]
people = f"사람이 전부 직접 찾는 기준선({config.HUMAN_BASELINE:,}원)"
if cheap:
    all_line = f"{people}보다 범위를 넘어 싼 검색은 {'·'.join(cheap)}입니다."
else:
    all_line = f"세 검색 모두 {people}보다 싸다고 할 수 없습니다."
if boots["full"]["high"] < 0:
    side = "BM25보다 범위를 넘어 싸지만"
elif boots["full"]["low"] > 0:
    side = "BM25보다 범위를 넘어 비싸고"
else:
    side = "BM25와 흔들림 범위 안이고"
full_line = (f"(판정 밖) 문서 전부 넣기는 {cost_text(rows['full'])}으로 "
             f"{side}, 질문마다 {rows['full']['tokens']}토큰을 넣습니다"
             f"(BM25 {base['tokens']}토큰). 문서가 작을 때만 쓸 수 있는 "
             "비교용 줄입니다.")
verdict = f"{graph_line} {vector_line} {all_line} {full_line}"
print(verdict)
# 면접 답변: 질문 유형부터, 이긴 방법과 그 값
multi = rt.type_counts(tests)["다중 홉"]
empty = sum(not saved["graph"][q["id"]] for q in tests)
won = [n for m, n in (("vector", "벡터 검색"), ("graph", "지식그래프"))
       if is_win(checks[m])]
if won:
    names = "·".join(won)
    said = f"{names}{topic(names)} BM25보다 범위를 넘어 쌌습니다"
else:
    said = "벡터 검색과 지식그래프는 BM25보다 싸다고 할 수 없었습니다"
interview = (
    f"질문 유형을 먼저 세어 봤습니다. 가상 사내 문서 질문 {len(tests)}개 "
    f"중 여러 문서를 건너야 하는 질문은 {multi}개였고, {said}. "
    f"그래프는 만드는 데 문단마다 한 번씩 {build['calls']}번 불렀고, "
    f"질문 속 개체를 못 찾은 {empty}개 질문에는 문단을 하나도 넣지 "
    "못했습니다.")
if boots["full"]["high"] < 0:
    interview += " 다만 문서가 이만큼 작으면 통째로 넣는 쪽이 BM25보다 쌌습니다."
print("면접 답변:", interview)
for check in checks.values():
    check["base"] = "BM25"
for check in all_checks.values():
    check["base"] = "사람이 전부 직접 찾기"
record = rt.record_rag_verdict(
    table, verdict, interview,
    models={"전통": "BM25(bm25s) + kiwipiepy 형태소",
            "딥러닝": f"{config.E5_MODEL} 벡터 검색",
            "LLM": f"{GEMINI_MODEL} 트리플 추출 지식그래프(networkx)",
            "답": f"{GEMINI_MODEL}(모든 방법 같은 프롬프트, 문단 "
                 f"{config.TOP_K}개)"},
    task="사내 문서(규정·사양·조직·프로젝트·회의록) 질문에 근거 "
         "문단을 찾아 답하기",
    data=f"책이 만든 가상 회사 문서 {len(docs)}개(문단 "
         f"{len(passages)}개), 질문 예시 {len(shown)}·채점 {len(tests)}",
    checks=[*checks.values(), *all_checks.values()], stage="최종",
    assumptions={
        **rt.data_versions(),
        "유형": rt.type_counts(tests),
        "k": config.TOP_K,
        "정답 근거": "엄격(사실마다 정해진 문단)·느슨(같은 사실의 모든 "
                 "문단), 재현율 범위에만",
        "단가": {**rt.default_prices(), "기준선": config.HUMAN_BASELINE,
               "식 정한 날": config.COST_RULE_DATE},
        "API 단가": f"입력 ${config.PRICE_INPUT}·출력 "
                  f"${config.PRICE_OUTPUT}(100만 토큰당), 확인 "
                  f"{config.RAG_PRICE_DATE}",
        "환율": f"{config.WON_PER_DOLLAR:,}원/달러({config.RATE_DATE})",
        "e5 리비전": config.E5_REVISION,
        "회차": f"답 {config.RAG_RUNS}회(가운데 회차), 그래프 추출 "
              f"{config.RAG_RUNS}회(답은 {graph_run}회 그래프로만)",
        "인덱싱": f"그래프 한 번 {build['calls']}번·약 "
               f"{build['won']:,.0f}원, 월 1회 다시 만들고 월 "
               f"{config.MONTH_QUESTIONS:,}문항이면 1,000문항당 약 "
               f"{month:,.0f}원",
        "판정 규칙": "답 3회 범위 겹침 + 짝지은 층별 부트스트랩 "
                 "5,000번(질문 유형별 층, seed 42, 95% 구간이 0을 "
                 "품으면 흔들림 안). 기준 BM25, 사람 기준선은 고정값"},
    packages=("bm25s", "kiwipiepy", "sentence-transformers",
              "networkx", "google-genai"))
compare_path = save_compare(table, "ch11-compare")
