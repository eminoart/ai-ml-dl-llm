"""11장 사내 문서 검색: 문서·문단·질문 읽기, 근거 재현율, 답 채점, 비용

앞쪽은 채점과 비용 식(방법을 돌리기 전에 정함, 결정 172·E10), 뒤쪽은
검색 방법(BM25·벡터·그래프)과 제미나이 답 만들기다. 문서는 책이 만든
가상 회사 '솔바람가전'의 것이다.
"""
import contextlib
import datetime
import hashlib
import io
import json
import re
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .classify import append_cache, cache_path, read_cache, sha
from .compare import VERDICT_FILE, against, boot_result, record_verdict
from .compare import overlap as range_overlap
from .llm import usage_of
from .report import show

# 옵시디언식 위키링크: [[문서]] · [[문서|보이는 글]] · [[문서#제목|글]]
LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
# 문장 끝: '다.'·'요.' 뒤 빈칸(긴 문단을 자를 때만 쓴다)
SENTENCE_END = re.compile(r"(?<=[다요]\.)\s+")


# --- 문서와 문단 -------------------------------------------------------

def plain_text(text):
    """위키링크를 보이는 글로 바꾼다: [[org-cs|고객서비스본부]] → 고객서비스본부"""
    return LINK.sub(lambda m: m.group(2) or m.group(1), text)


def wikilinks(text):
    """글 속 위키링크가 가리키는 문서 이름 목록(나온 순서, 겹치면 한 번)"""
    names = [m.group(1).strip() for m in LINK.finditer(text)]
    return list(dict.fromkeys(names))


def load_docs(folder=None):
    """docs/*.md를 이름 순서로 읽는다. 첫 줄 '# 제목'이 문서 제목"""
    folder = Path(folder or config.DOCS_FOLDER / "docs")
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].removeprefix("# ").strip()
        docs.append({"doc": path.stem, "title": title, "text": text})
    return docs


def cut_long(text, limit=None):
    """limit보다 긴 글을 문장 경계에서 limit 이하 조각들로 자른다"""
    limit = limit or config.PASSAGE_MAX
    pieces, now = [], ""
    for sentence in SENTENCE_END.split(text):
        if now and len(now) + 1 + len(sentence) > limit:
            pieces.append(now)
            now = sentence
        else:
            now = f"{now} {sentence}".strip()
    return pieces + [now] if now else pieces


def split_passages(docs):
    """문서를 문단으로 나눈다(제목 줄·빈 줄 기준, 겹침 없음, E4)

    문단 ID는 '문서이름#번호'(1부터). text는 위키링크를 푼 글, raw는 원문
    """
    passages = []
    for doc in docs:
        section, number = "", 0
        for block in doc["text"].split("\n\n"):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            if block.startswith("## "):
                section = block.removeprefix("## ").strip()
                continue
            for piece in cut_long(plain_text(block)):
                number += 1
                passages.append({
                    "id": f"{doc['doc']}#{number}", "doc": doc["doc"],
                    "title": doc["title"], "section": section,
                    "text": piece, "raw": block})
    return passages


def passage_table(passages):
    """문단 ID → 문단 dict"""
    return {p["id"]: p for p in passages}


# --- 사실 표 ------------------------------------------------------------

def load_facts(path=None):
    """facts.yaml을 읽어 사실 목록 하나로 편다(종류는 kind 칸에)"""
    import yaml  # 코랩 기본 설치(PyYAML)

    path = Path(path or config.DOCS_FOLDER / "facts.yaml")
    groups = yaml.safe_load(path.read_text(encoding="utf-8"))
    facts = []
    for kind, items in groups.items():
        for item in items:
            facts.append({"kind": kind, "also": [], "ignore": [],
                          **item})
    return facts


def holds(passage, words):
    """문단 글에 words가 모두 들어 있나(띄어쓰기는 그대로 비교)"""
    return all(word in passage["text"] for word in words)


def fact_problems(fact, table, passages):
    """사실 하나의 문제 목록(check_facts가 쓴다)

    also_find가 있으면 also 문단은 그 말로 확인한다(같은 사실을 다른
    말로 다시 쓴 문단)
    """
    rules = [(fact["where"], fact["find"])]
    words = fact.get("also_find", fact["find"])
    rules += [(pid, words) for pid in fact["also"]]
    problems = []
    for pid, need in rules:
        if pid not in table:
            problems.append(f"없는 문단 {pid}")
        elif not holds(table[pid], need):
            problems.append(f"{pid}에 {need} 없음")
    problems += [f"ignore {pid}는 필요 없음" for pid in fact["ignore"]
                 if pid in table and not holds(table[pid], fact["find"])
                 and not holds(table[pid], words)]
    listed = {pid for pid, _ in rules} | set(fact["ignore"])
    for need in {tuple(fact["find"]), tuple(words)}:
        problems += [f"적지 않은 {p['id']}에도 {list(need)}" for p in passages
                     if p["id"] not in listed and holds(p, need)]
    return problems


def check_facts(facts, passages):
    """사실마다 정해진 문단에 실제로 있나, 적지 않은 문단에도 있나

    문제 한 줄씩 돌려준다. 빈 목록이면 사실 표와 문서가 맞는다
    """
    table = passage_table(passages)
    problems = []
    ids = [f["id"] for f in facts]
    problems += [f"{i}: 같은 ID가 또 있음" for i in set(ids)
                 if ids.count(i) > 1]
    for fact in facts:
        problems += [f"{fact['id']}: {line}"
                     for line in fact_problems(fact, table, passages)]
    return problems


def fact_table(facts):
    """사실 ID → 사실 dict"""
    return {f["id"]: f for f in facts}


def evidence(fact_ids, facts):
    """질문이 쓰는 사실들의 정답 근거(E8)

    엄격 = 사실마다 정해진 문단 하나, 느슨 = 같은 사실을 담은 모든 문단.
    둘 다 '사실마다 한 묶음'의 목록이다(다중 홉은 홉마다 한 묶음)
    """
    table = fact_table(facts)
    strict = [[table[f]["where"]] for f in fact_ids]
    loose = [[table[f]["where"], *table[f]["also"]] for f in fact_ids]
    return strict, loose


# --- 질문 ---------------------------------------------------------------

def load_questions(path=None, split=None):
    """questions.jsonl을 읽는다. split='예시'·'채점'이면 그쪽만"""
    path = Path(path or config.DOCS_FOLDER / "questions.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [q for q in rows if split is None or q["split"] == split]


def type_counts(questions):
    """유형별 질문 수(QUESTION_TYPES 순서)"""
    return {t: sum(q["type"] == t for q in questions)
            for t in config.QUESTION_TYPES}


# --- 근거 재현율 ---------------------------------------------------------

def top_ids(found, k=None):
    """검색 결과 앞에서 k개(겹친 ID는 한 번만 센다)"""
    k = k or config.TOP_K
    return list(dict.fromkeys(found))[:k]


def recall_at_k(groups, found, k=None):
    """근거 재현율@k: 근거 묶음 가운데 상위 k개 안에 든 묶음의 비율

    묶음 안의 문단 하나만 들어도 그 묶음은 찾은 것이다. 근거가 없는
    질문('답 없음')은 None(재현율 평균에서 뺀다, E9)
    """
    if not groups:
        return None
    top = set(top_ids(found, k))
    return sum(bool(top & set(g)) for g in groups) / len(groups)


def all_found(groups, found, k=None):
    """근거 묶음을 상위 k개 안에 모두 가져왔나(다중 홉 완전 재현)"""
    if not groups:
        return None
    return recall_at_k(groups, found, k) == 1.0


def mean_recall(questions, results, rule="strict", k=None):
    """질문 평균 재현율@k. results는 질문 ID → 찾은 문단 ID 목록"""
    values = [recall_at_k(q[rule], results.get(q["id"], []), k)
              for q in questions]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


# --- 답 채점 -------------------------------------------------------------

def normalize(text):
    """비교용 글: 유니코드 정리(㎡ → m2), 소문자, 빈칸·쉼표·따옴표 지움"""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[\s,.·'\"“”‘’()\[\]]", "", text)


def is_unknown(answer):
    """'모름'(또는 그런 뜻의 말)이거나 빈 답인가"""
    norm = normalize(answer)
    return not norm or any(w in norm for w in config.UNKNOWN_WORDS)


def has_any(norm, words):
    """정규화한 답에 words 가운데 하나라도 들어 있나"""
    return any(normalize(w) in norm for w in words)


def score_answer(question, answer):
    """답 하나를 채점한다(LLM 채점 없음, E9)

    answered: 답을 했나('모름'이 아님), correct: 맞았나.
    '답 없음' 질문은 '모름'이 맞음이다. 답이 ANSWER_MAX보다 길면
    여러 값을 늘어놓은 것으로 보고 오답('전체' 질문은 세 배까지 허용)
    """
    if is_unknown(answer):
        return {"answered": False,
                "correct": question["type"] == "답 없음"}
    norm = normalize(answer)
    if question["type"] == "답 없음":
        return {"answered": True, "correct": False}
    if question["type"] == "전체":
        if len(norm) > 3 * config.ANSWER_MAX:
            return {"answered": True, "correct": False}
        hits = sum(has_any(norm, item) for item in question["items"])
        return {"answered": True,
                "correct": hits >= config.ITEMS_NEEDED}
    right = has_any(norm, question["answers"])
    wrong = has_any(norm, question.get("wrong", []))
    short = len(norm) <= config.ANSWER_MAX
    return {"answered": True, "correct": right and not wrong and short}


# --- 비용 ---------------------------------------------------------------

def question_cost(score, api_won=0.0, prices=None):
    """질문 한 건의 가정 비용(원, 결정 172·E41)

    모름 → 사람이 찾음 FIND_COST. 답함 → 확인 CHECK_COST,
    틀렸으면 BAD_ANSWER_COST를 더한다. API 요금(원)은 그대로 더한다.
    prices({"find", "bad", "check"})를 주면 그 단가로(고쳐 보기)
    """
    prices = prices or default_prices()
    if not score["answered"]:
        return prices["find"] + api_won
    miss = 0 if score["correct"] else prices["bad"]
    return prices["check"] + miss + api_won


def default_prices():
    """책의 단가(config): 모름·오답·확인"""
    return {"find": config.FIND_COST, "bad": config.BAD_ANSWER_COST,
            "check": config.CHECK_COST}


def cost_per_1000(scores, api_won=None):
    """1,000문항당 가정 비용(원). api_won은 질문마다 원 단위 요금 목록"""
    api_won = api_won or [0.0] * len(scores)
    costs = [question_cost(s, w) for s, w in zip(scores, api_won)]
    return round(float(np.mean(costs)) * 1000)


def human_baseline(questions):
    """기준선 '사람이 전부 직접 찾기': 모든 질문을 모름으로 둔 점수"""
    return [{"answered": False, "correct": q["type"] == "답 없음"}
            for q in questions]


def answer_label(score):
    """채점 한 칸 → '맞음'·'모름'·'틀림'('답 없음'의 모름은 맞음)"""
    if score["correct"]:
        return "맞음"
    return "틀림" if score["answered"] else "모름"


def answer_summary(scores):
    """정답률·모름 수·오답 수"""
    n = len(scores)
    right = sum(s["correct"] for s in scores)
    unknown = sum(not s["answered"] for s in scores)
    wrong = sum(s["answered"] and not s["correct"] for s in scores)
    return {"정답률": right / n if n else None, "모름": unknown,
            "오답": wrong, "문항": n}


def bootstrap_paired(cost_a, cost_b, strata, n=None, seed=None):
    """같은 질문 세트의 질문별 비용 두 벌로 잰 1,000문항당 차이(a-b)

    질문 유형(strata)마다 그 유형의 질문 수만큼 다시 뽑는다(층을 나눈
    짝지은 부트스트랩, 결정 145·E11). 95% 구간과 a가 더 싼 비율
    """
    n = n or config.BOOT_ROUNDS
    seed = config.SEED if seed is None else seed
    diff = np.asarray(cost_a, float) - np.asarray(cost_b, float)
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    sums = np.zeros(n)
    for name in sorted(set(strata.tolist())):
        part = diff[strata == name]
        picks = rng.integers(0, len(part), size=(n, len(part)))
        sums += part[picks].sum(axis=1)
    diffs = sums / len(diff) * 1000
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": int(round(low)), "high": int(round(high)),
            "a_cheaper": round(float(np.mean(diffs < 0)), 3),
            "n": n, "seed": seed}


# --- 질문과 문서의 낱말 겹침(함정 4) -----------------------------------

# 겹침을 셀 때 남기는 품사: 일반·고유 명사, 동사·형용사 줄기, 어근,
# 숫자, 영문(모델 코드). 조사·어미·의존 명사는 뺀다
WORD_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SN", "SL"}


def content_words(text, kiwi):
    """글의 내용어 집합(kiwipiepy 형태소, 소문자)"""
    return {t.form.lower() for t in kiwi.tokenize(text)
            if t.tag.split("-")[0] in WORD_TAGS}


def word_overlap(question, passages, kiwi, with_title=False):
    """질문 내용어 가운데 정답 근거(엄격) 문단에도 나오는 비율

    질문을 문서 문장에서 베꼈으면 1에 가깝다(BM25가 부풀려짐).
    with_title이면 문단 앞에 문서 제목을 붙여 센다. 근거가 없는
    '답 없음' 질문은 None
    """
    ids = [pid for group in question["strict"] for pid in group]
    if not ids:
        return None
    table = passage_table(passages)
    asked = content_words(question["question"], kiwi)
    texts = [(table[i]["title"] + " " if with_title else "")
             + table[i]["text"] for i in ids]
    seen = set().union(*(content_words(t, kiwi) for t in texts))
    return len(asked & seen) / len(asked) if asked else 0.0


# === 2단계: 검색 방법 ====================================================
# 모든 방법이 '문서 제목 + 문단'을 같은 글로 쓴다(E45). 제품 코드가
# 문서 제목에만 있는 문단이 많아서다

def passage_input(passage):
    """검색·추출·답 프롬프트에 넣는 문단 글: 첫 줄 문서 제목"""
    return f"{passage['title']}\n{passage['text']}"


def rank_by(scores, passages, k=None):
    """점수가 높은 순서로 문단 ID k개(같으면 문서 순서)"""
    k = k or config.TOP_K
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [passages[i]["id"] for i in order]


# --- 키워드: BM25 + 형태소 ---------------------------------------------

def keyword_tokens(text, kiwi):
    """BM25에 넣을 낱말 목록(겹침 표와 같은 품사, 여러 번 나오면 여러 번)"""
    return [t.form.lower() for t in kiwi.tokenize(text)
            if t.tag.split("-")[0] in WORD_TAGS]


def bm25_index(passages, kiwi):
    """문단마다 낱말 목록을 만들어 BM25 색인을 만든다(기본 매개변수)"""
    import bm25s  # 준비 셀에서 설치

    tokens = [keyword_tokens(passage_input(p), kiwi) for p in passages]
    index = bm25s.BM25()
    index.index(tokens, show_progress=False)
    return index


def bm25_search(index, passages, question, kiwi, k=None):
    """질문 낱말로 BM25 점수가 높은 문단 ID k개"""
    scores = index.get_scores(keyword_tokens(question, kiwi))
    return rank_by(scores, passages, k)


# --- 벡터: multilingual-e5-small ----------------------------------------

def load_e5():
    """벡터 검색 모델(약 470MB, 처음 한 번 받는다). CPU로 충분하다"""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.E5_MODEL, device="cpu",
                               revision=config.E5_REVISION)


def embed_texts(model, texts, *, prefix):
    """글 목록 → 길이 1인 벡터들. e5는 질문에 'query: ', 문단에
    'passage: '를 붙여야 한다(모델 카드). 빼면 prefix=''"""
    return model.encode([prefix + t for t in texts], batch_size=32,
                        normalize_embeddings=True,
                        convert_to_numpy=True)


def vector_search(question_vec, passage_vecs, passages, k=None):
    """코사인 유사도(길이 1 벡터의 내적)가 큰 문단 ID k개"""
    return rank_by(passage_vecs @ question_vec, passages, k)


# --- 지식그래프: 작은 온톨로지 ------------------------------------------
# 예시 20문항과 문서만 보고 정했다(E7·E14). 사실 표(facts.yaml)는 쓰지
# 않는다(E42). 관계는 '주어 → 목적어' 방향으로 읽는다
ENTITY_KINDS = ("사람", "조직", "제품", "규정", "프로젝트")
RELATIONS = {
    "소속": "사람이나 팀이 더 큰 조직에 속함(사람 → 조직)",
    "책임": "사람이 조직·프로젝트를 이끌거나 맡음(팀장·PM·담당)",
    "개발": "조직이 제품을 만들거나 개발함(조직 → 제품)",
    "대상": "프로젝트가 다루는 제품(프로젝트 → 제품)",
    "공급": "협력사가 부품·제품을 납품함(조직 → 제품)",
    "부품": "제품에 들어가는 부품·소모품(제품 → 부품 제품)",
    "적용": "규정이 제품·조직·업무에 적용됨(규정 → 대상)",
    "개정": "새 판 규정이 옛 판을 바꿈(새 규정 → 옛 규정)",
}
EXTRACT_HEAD = (
    "생활가전 회사의 사내 문서 문단에서 개체와 관계를 뽑으세요.\n"
    "개체 종류: " + ", ".join(ENTITY_KINDS) + "\n"
    "관계(주어 → 목적어):\n"
    + "\n".join(f"- {name}: {say}" for name, say in RELATIONS.items())
    + "\n규칙: 문단(첫 줄은 문서 제목)에 적힌 관계만 뽑으세요. 제품은 "
    "모델 코드가 있으면 모델 코드(예: SB-AP710)만, 없으면 제품 이름을 "
    "쓰세요. 사람은 직급 없이 이름만, 조직은 가장 작은 단위 이름 "
    "하나만(예: 청소가전개발팀, 맑은여울필터) 쓰세요. 문서 제목이 "
    "프로젝트나 규정이면 그 이름을 개체로 써도 됩니다. 없으면 빈 목록.")


def triple_schema(fixed=True):
    """트리플 JSON 스키마. fixed=False면 관계·종류를 enum으로 묶지
    않는다(틀린 장면: 관계 이름이 흩어지는지 보기)"""
    kind = {"type": "string"}
    relation = {"type": "string"}
    if fixed:
        kind = {"type": "string", "enum": list(ENTITY_KINDS)}
        relation = {"type": "string", "enum": list(RELATIONS)}
    item = {"type": "object",
            "properties": {"주어": {"type": "string"}, "주어 종류": kind,
                           "관계": relation, "목적어": {"type": "string"},
                           "목적어 종류": kind},
            "required": ["주어", "주어 종류", "관계", "목적어",
                         "목적어 종류"]}
    return {"type": "object",
            "properties": {"트리플": {"type": "array", "items": item}},
            "required": ["트리플"]}


# 예시 질문 근거 문단 20개: enum 없이도 한 번 뽑아 관계 이름이 흩어지는지
# 본다(E14 틀린 장면 후보)
FREE_IDS = ("spec-vc510#1", "org-rnd#4", "spec-wp450#2",
            "meet-2026-08-19#2", "spec-cf300#4", "rule-as-2026#2",
            "spec-ap720#1", "proj-app#3", "spec-af150#1", "org-rnd#3",
            "proj-rice#1", "proj-app#2", "spec-dh220#1", "org-rnd#2",
            "org-cs#4", "rule-overseas#1", "spec-rc900#3",
            "rule-remote#1", "rule-security#3", "org-cs#2")


def extract_prompt(passage):
    return f"{EXTRACT_HEAD}\n\n문단:\n{passage_input(passage)}"


def parse_triples(text, fixed=True):
    """응답 글 → 트리플 목록. JSON이 깨지면 None. fixed면 목록 밖
    관계·종류는 버린다"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    items = answer.get("트리플") if isinstance(answer, dict) else None
    if not isinstance(items, list):
        return None
    keep = []
    for item in items:
        if not isinstance(item, dict):
            continue
        row = {k: str(item.get(k) or "").strip()
               for k in ("주어", "주어 종류", "관계", "목적어", "목적어 종류")}
        if not row["주어"] or not row["목적어"]:
            continue
        if fixed and (row["관계"] not in RELATIONS
                      or row["주어 종류"] not in ENTITY_KINDS
                      or row["목적어 종류"] not in ENTITY_KINDS):
            continue
        keep.append(row)
    return keep


def node_key(name):
    """개체 이름 → 그래프 노드 키(빈칸·따옴표를 지운 소문자)"""
    return normalize(name)


def build_graph(triples):
    """트리플 표(passage, 주어, 관계, 목적어 …) → networkx 그래프

    노드는 개체(이름이 같으면 한 노드), 간선은 트리플 하나, 간선에
    그 트리플을 뽑은 문단 ID를 단다
    """
    import networkx as nx

    graph = nx.MultiDiGraph()
    for row in triples:
        ends = []
        for side in ("주어", "목적어"):
            key = node_key(row[side])
            if key not in graph:
                graph.add_node(key, name=row[side],
                               kind=row[f"{side} 종류"])
            ends.append(key)
        if ends[0] != ends[1]:
            graph.add_edge(*ends, relation=row["관계"],
                           passage=row["passage"])
    return graph


def link_entities(question, graph):
    """질문 글에 이름이 그대로 든 개체(LLM 없이 글자 비교)

    두 글자 이상만, 다른 찾은 이름 안에 든 짧은 이름은 뺀다
    """
    asked = normalize(question)
    found = [n for n in graph if len(n) >= 2 and n in asked]
    return [n for n in found
            if not any(n != m and n in m for m in found)]


def graph_search(graph, seeds, passages, k=None, hops=None):
    """질문 개체에서 hops만큼 건너간 간선의 문단을 모아 k개로 자른다

    줄 세우기(E13): 이어지는 경로(개체·간선 짝) 수가 많은 문단 →
    홉이 짧은 문단 → 문서 순서. 개체가 없으면 빈 목록
    """
    import networkx as nx

    hops = hops or config.GRAPH_HOPS
    order = {p["id"]: i for i, p in enumerate(passages)}
    plain = graph.to_undirected(as_view=True)
    paths, near = {}, {}
    for seed in seeds:
        dist = nx.single_source_shortest_path_length(plain, seed,
                                                     cutoff=hops - 1)
        seen = set()
        for node in dist:
            for u, v, key, data in plain.edges(node, keys=True,
                                               data=True):
                if (u, v, key) in seen or (v, u, key) in seen:
                    continue
                seen.add((u, v, key))
                pid = data["passage"]
                hop = min(dist.get(u, hops), dist.get(v, hops)) + 1
                paths[pid] = paths.get(pid, 0) + 1
                near[pid] = min(near.get(pid, hops), hop)
    ranked = sorted(paths, key=lambda p: (-paths[p], near[p], order[p]))
    return ranked[:k or config.TOP_K]


def graph_summary(graph):
    """노드·간선 수, 관계별 간선 수"""
    relations = pd.Series([d["relation"] for *_, d in
                           graph.edges(data=True)]).value_counts()
    return {"nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "relations": relations.to_dict()}


# --- 옵시디언식 위키링크 그래프(사람이 단 연결) ---------------------------

def wikilink_graph(docs):
    """문서 → 문서 그래프. 간선은 [[위키링크]] 하나(관계 이름 없음)"""
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_nodes_from(d["doc"] for d in docs)
    for doc in docs:
        for target in wikilinks(doc["text"]):
            graph.add_edge(doc["doc"], target)
    return graph


def wikilink_search(link_graph, ranking, passages, k=None):
    """BM25 1등 문단의 문서와 위키링크로 이어진 문서 안에서만
    BM25 순서로 k개(ranking은 BM25 전체 순위)"""
    doc_of = {p["id"]: p["doc"] for p in passages}
    start = doc_of[ranking[0]]
    near = {start, *link_graph.successors(start),
            *link_graph.predecessors(start)}
    kept = [pid for pid in ranking if doc_of[pid] in near]
    return kept[:k or config.TOP_K]


# --- 찾은 문단 저장(짧은 길과 답 저장 응답이 쓴다) ------------------------
SEARCH_FILE = "ch11-search.csv"


def search_rows(method, results, run=1):
    """질문 ID → 문단 ID 목록 을 긴 표 줄로"""
    return [{"method": method, "run": run, "id": qid, "rank": i,
             "passage": pid}
            for qid, found in results.items()
            for i, pid in enumerate(found, 1)]


def keep_search(rows):
    """찾은 문단 표를 saved/에 쓴다(저자이 만들 때만)"""
    path = config.SAVED_DIR / SEARCH_FILE
    pd.DataFrame(rows).to_csv(path, index=False)
    print("저장:", path)


def read_search(method, run=1, ids=None):
    """책이 저장한 찾은 문단: 질문 ID → 문단 ID 목록(빈 목록 포함)"""
    table = pd.read_csv(config.SAVED_DIR / SEARCH_FILE)
    part = table[(table["method"] == method) & (table["run"] == run)]
    found = {qid: [] for qid in ids or []}
    for qid, rows in part.sort_values("rank").groupby("id"):
        found[qid] = rows["passage"].tolist()
    return found


def same_search(found, saved):
    """다시 찾은 결과가 저장본과 같은 질문 수"""
    return sum(found.get(q, []) == saved.get(q, []) for q in saved)


# --- 답 만들기(모든 방법이 같은 프롬프트, E13·E17) ----------------------
ANSWER_HEAD = (
    f"오늘은 {config.TODAY_TEXT}입니다. 생활가전 회사 솔바람가전 직원의 "
    "질문에 아래 사내 문서 문단만 근거로 답하세요.\n"
    "- 문단에 답이 없으면 '모름'이라고만 쓰세요.\n"
    "- 답은 값이나 이름만 한 줄로 짧게 쓰세요.\n"
    "- 여러 가지를 정리해 달라는 질문이면 항목을 쉼표로 짧게 늘어놓으세요.")


# 누수 판(E7, c17): 채점 질문의 틀린 답을 보고 고친 프롬프트. 판정에는
# 쓰지 않고 '채점 질문으로 다듬으면 얼마나 좋아 보이나'만 잰다
LEAK_HEAD = (
    f"오늘은 {config.TODAY_TEXT}입니다. 생활가전 회사 솔바람가전 직원의 "
    "질문에 아래 사내 문서 문단을 근거로 답하세요.\n"
    "- 사람·팀·본부를 건너가야 하는 질문은 문단들을 이어서 답하세요"
    "(예: 책임자 → 소속 팀 → 팀장).\n"
    "- 두 가지를 견주는 질문은 두 값을 찾아 더 큰 쪽 이름만 쓰세요.\n"
    "- 규정이 개정 전·후로 있으면 오늘 적용되는 판을 쓰세요.\n"
    "- 단서가 전혀 없을 때만 '모름'이라고 쓰세요.\n"
    "- 답은 값이나 이름만 한 줄로 짧게 쓰세요.\n"
    "- 여러 가지를 정리해 달라는 질문이면 항목을 쉼표로 짧게 늘어놓으세요.")


def context_text(passages):
    """문단들 → 프롬프트의 문단 칸. 없으면 '(문단 없음)'"""
    if not passages:
        return "(문단 없음)"
    return "\n\n".join(f"[문단 {i}] {passage_input(p)}"
                       for i, p in enumerate(passages, 1))


def answer_prompt(question, passages, head=None):
    """답 프롬프트. passages는 넣을 문단 dict 목록(빈 목록 = 검색 없이)"""
    return (f"{head or ANSWER_HEAD}\n\n문단:\n{context_text(passages)}"
            f"\n\n질문: {question['question']}\n답:")


def api_won(usage):
    """토큰 수 → 원(유료 표준 단가 × 환율). 질문 하나에 1원도 안 돼
    반올림하지 않는다"""
    if not usage:
        return 0.0
    out = (usage.get("output_tokens") or 0) + (
        usage.get("thoughts_tokens") or 0)
    dollars = ((usage.get("input_tokens") or 0) * config.PRICE_INPUT
               + out * config.PRICE_OUTPUT) / 1_000_000
    return dollars * config.WON_PER_DOLLAR


# --- 제미나이 호출과 저장 응답 ------------------------------------------
CALL_LOG = "ch11-calls.json"  # 11장 호출 수 기록(saved/llm/)
ANSWER_CACHE = "ch11-answer"
TRIPLE_CACHE = "ch11-triples"
_CALL_LOCK = threading.Lock()


class RagCallLimitError(RuntimeError):
    """11장 호출 상한에 닿음"""


def calls_path():
    return config.SAVED_DIR / "llm" / CALL_LOG


def rag_calls_used():
    """11장에서 지금까지 보낸 횟수(실패한 요청·재시도도 센다)"""
    path = calls_path()
    if not path.exists():
        return 0
    return json.loads(path.read_text(encoding="utf-8"))["used"]


def count_rag_call(limit=None):
    """보내기 직전에 한 번 센다. 상한에 닿았으면 보내지 않고 멈춘다"""
    limit = limit or config.RAG_CALL_LIMIT
    with _CALL_LOCK:
        used = rag_calls_used()
        if used >= limit:
            raise RagCallLimitError(
                f"호출 상한 {limit}번에 닿음(지금까지 {used}번): 멈추고 "
                "저자에게 알림")
        path = calls_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"limit": config.RAG_CALL_LIMIT, "used": used + 1}
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def call_gemini(client, prompt, schema=None):
    """글 하나를 보내 응답을 받는다. schema가 있으면 JSON으로"""
    from google.genai import types

    setup = None
    if schema is not None:
        setup = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema)
    return client.models.generate_content(
        model=config.GEMINI_MODEL, contents=prompt, config=setup)


def live_record(client, ids, prompt, schema=None):
    """실제로 한 번 묻고 저장 응답 한 줄로 만든다(키 값은 남기지 않음)"""
    qid, kind, run = ids
    start = time.perf_counter()
    response = call_gemini(client, prompt, schema)
    return {"id": qid, "kind": kind, "run": run,
            "model": config.GEMINI_MODEL,
            "model_version": response.model_version,
            "date": datetime.date.today().isoformat(),
            "tier": config.KEY_TIER or "unknown",
            "prompt_sha": sha(prompt), "text": response.text or "",
            "seconds": round(time.perf_counter() - start, 3),
            "usage": usage_of(response)}


# --- 저장 응답 읽기 -------------------------------------------------------

def read_triples(passages, kind="enum", runs=None, cache=TRIPLE_CACHE):
    """저장 응답에서 회차마다 트리플 표(문단 ID를 붙임)를 읽는다

    보낸 글이 지금 문단과 다르면 몇 개인지 알린다
    """
    saved = read_cache(cache)
    runs = runs or config.RAG_RUNS
    tables, changed, broken = [], 0, 0
    for run in range(1, runs + 1):
        rows = []
        for p in passages:
            item = saved.get((p["id"], kind, run))
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"{p['id']} {kind} {run}회")
            changed += item["prompt_sha"] != sha(extract_prompt(p))
            found = parse_triples(item["text"], kind == "enum")
            broken += found is None
            rows += [{"passage": p["id"], **t} for t in found or []]
        tables.append(pd.DataFrame(rows))
    if changed:
        print(f"주의: 보낸 글이 저장 응답과 다른 문단 {changed}개")
    print(f"트리플 {kind}: 저장 응답 {len(passages) * runs}건"
          f" · 형식 깨짐 {broken}건")
    return tables


def read_answers(questions, prompts, kind, runs=None,
                 cache=ANSWER_CACHE):
    """저장 응답 답을 채점해 표로(질문 × 회차 한 줄)

    prompts는 질문 ID → 지금 만든 프롬프트. 저장 응답을 만든 글과
    다르면(검색 결과가 바뀜) 몇 개인지 알린다
    """
    saved = read_cache(cache)
    runs = runs or config.RAG_RUNS
    rows, changed = [], 0
    for run in range(1, runs + 1):
        for q in questions:
            item = saved.get((q["id"], kind, run))
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"{q['id']} {kind} {run}회")
            changed += item["prompt_sha"] != sha(prompts[q["id"]])
            rows.append(answer_row(q, item, run))
    if changed:
        print(f"주의: 프롬프트가 저장 응답과 다른 답 {changed}건")
    return pd.DataFrame(rows)


def answer_row(question, item, run):
    """저장 응답 한 줄 → 채점한 표 한 줄"""
    usage = item.get("usage") or {}
    score = score_answer(question, item["text"])
    return {"id": question["id"], "type": question["type"], "run": run,
            "answer": item["text"].strip(), **score,
            "input_tokens": usage.get("input_tokens") or 0,
            "output_tokens": (usage.get("output_tokens") or 0)
            + (usage.get("thoughts_tokens") or 0),
            "api_won": api_won(usage)}


def contexts(method, questions, passages, found=None):
    """질문 ID → 답 프롬프트에 넣을 문단 목록

    closed(검색 없이)는 빈 목록, full(문서 전부)은 문단 전부, 나머지는
    found(질문 ID → 찾은 문단 ID)의 문단
    """
    if method == "closed":
        return {q["id"]: [] for q in questions}
    if method == "full":
        return {q["id"]: list(passages) for q in questions}
    table = passage_table(passages)
    return {q["id"]: [table[pid] for pid in found.get(q["id"], [])]
            for q in questions}


def method_answers(method, questions, passages, found=None, kind=None,
                   runs=None, head=None):
    """방법 하나의 저장 응답 답을 채점한 표(질문 × 회차)"""
    given = contexts(method, questions, passages, found)
    prompts = {q["id"]: answer_prompt(q, given[q["id"]], head)
               for q in questions}
    return read_answers(questions, prompts, kind or method, runs)


def extraction_usage(passages, run=1, cache=TRIPLE_CACHE):
    """그래프 한 번 만들기(문단마다 한 번)의 호출 수·토큰·원"""
    saved = read_cache(cache)
    items = [saved[(p["id"], "enum", run)] for p in passages]
    usages = [item.get("usage") or {} for item in items]
    return {"calls": len(items),
            "input_tokens": sum(u.get("input_tokens") or 0
                                for u in usages),
            "won": sum(api_won(u) for u in usages),
            "seconds": sum(item["seconds"] for item in items)}


# --- 방법별 점수·비교 ------------------------------------------------------

def live_answer(prompt):
    """키가 있으면 한 번 실제로 묻는다(저장하지 않음). 키가 없거나 한도
    초과·서버 오류면 그 이유를 찍고 None"""
    import httpx
    from google.genai import errors

    from .llm import find_key
    from .speech import gemini_client
    from .vision import fallback_reason, worth_retry

    key = find_key()
    if key is None:
        print("키 없음: 이 부분은 건너뛰고 저장 응답으로 이어 갑니다")
        return None
    try:
        response = call_gemini(gemini_client(key), prompt)
    except (errors.APIError, httpx.TimeoutException) as error:
        if not worth_retry(error):
            raise
        print(f"{fallback_reason(error)}로 저장 응답을 씁니다")
        return None
    return response.text or ""


def run_scores(table, with_api=True):
    """회차마다 1,000문항당 비용(API 포함/제외)·정답률·모름·오답"""
    rows = []
    for run, part in table.groupby("run"):
        scores = part[["answered", "correct"]].to_dict("records")
        fee = part["api_won"].tolist() if with_api else None
        rows.append({"run": run, "cost": cost_per_1000(scores, fee),
                     "no_api": cost_per_1000(scores),
                     **answer_summary(scores),
                     "tokens": part["input_tokens"].mean(),
                     "api_won": part["api_won"].mean()})
    return pd.DataFrame(rows)


def middle_run(table):
    """1,000문항당 비용이 가운데인 회차(같으면 앞 회차)"""
    runs = run_scores(table).sort_values(["cost", "run"],
                                         kind="stable")
    return int(runs["run"].iloc[len(runs) // 2])


def question_costs(table, run, prices=None):
    """한 회차의 질문별 비용(원, API 요금 포함, 질문 ID 순서)

    부트스트랩에 쓴다"""
    part = table[table["run"] == run].sort_values("id")
    return [question_cost(s, w, prices) for s, w in zip(
        part[["answered", "correct"]].to_dict("records"),
        part["api_won"])]


def human_costs(questions, prices=None):
    """사람이 전부 찾기: 질문마다 모름 단가(고정값, 다시 뽑지 않음)"""
    return [question_cost(s, prices=prices) for s in human_baseline(
        sorted(questions, key=lambda q: q["id"]))]


def strata_of(questions):
    """질문 ID 순서의 유형 목록(부트스트랩 층)"""
    return [q["type"] for q in sorted(questions, key=lambda q: q["id"])]


def reweighted(costs, strata, shares):
    """유형 비율을 shares(유형 → 비율, 합 1)로 바꾼 1,000문항당 비용"""
    table = pd.DataFrame({"cost": costs, "type": strata})
    means = table.groupby("type")["cost"].mean()
    return round(sum(means[t] * w for t, w in shares.items()) * 1000)


def hybrid(first, second, k=None):
    """두 검색 결과를 번갈아 하나씩 모아 k개(겹치면 한 번)"""
    mixed = []
    for i in range(max(len(first), len(second))):
        mixed += first[i:i + 1] + second[i:i + 1]
    return top_ids(mixed, k)


def middle_index(values):
    """값 목록에서 가운데 값의 회차(1부터, 같으면 앞 회차)"""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    return order[len(values) // 2] + 1


def pick_graph_run(questions, runs=None):
    """그래프 추출 회차 가운데 엄격 재현율@5가 가운데인 회차(E22: 답은
    이 대표 그래프 하나로만 만든다)"""
    ids = [q["id"] for q in questions]
    recalls = [mean_recall(questions, read_search("graph", run, ids))
               for run in range(1, (runs or config.RAG_RUNS) + 1)]
    return middle_index(recalls)


def judge_rag(row, base, boot):
    """판정(결정 118·145): 답 3회 범위가 겹치면 흔들림 안, 겹치지 않아도
    짝지은 층별 부트스트랩 95% 구간이 0을 품으면 흔들림 안"""
    check = {"method": row["name"], "kind": row["kind"],
             "short": row.get("short", row["name"]),
             "low": int(row["low"]), "high": int(row["high"]),
             "overlap": int(range_overlap(row, base)),
             "overlap_result": against(row, base),
             "rule": "답 3회 범위 겹침 + 짝지은 층별 부트스트랩",
             "bootstrap": boot}
    check["result"] = boot_result(check["overlap_result"], boot)
    return check


def recall_by_type(questions, results, rule="strict"):
    """질문 유형별 재현율@5(답 없음 유형은 뺀다)"""
    return {t: mean_recall([q for q in questions if q["type"] == t],
                           results, rule)
            for t in config.QUESTION_TYPES if t != "답 없음"}


def full_recall(questions, results, rule="strict"):
    """다중 홉 질문 가운데 근거를 모두 가져온 비율"""
    multi = [q for q in questions if q["type"] == "다중 홉"]
    hits = [all_found(q[rule], results.get(q["id"], [])) for q in multi]
    return sum(hits) / len(hits)


COST_1000 = "1,000문항당 가정 비용(원)"
RAG_COLUMNS = ["방법", COST_1000, "흔들림 범위(원)", "재현율@5(엄격~느슨)",
               "다중 홉 완전 재현", "정답률", "모름", "오답",
               "질문당 넣은 토큰", "만들기(한 번)", "1,000문항당 API",
               "설명 가능성", "판정", "사람이 전부 찾기 대비"]


def rag_table(rows):
    """11장 비교표(방법마다 한 줄)를 만들어 출력한다"""
    table = pd.DataFrame([{
        "방법": r["name"], COST_1000: f"{r['cost']:,}",
        "흔들림 범위(원)": ("-" if r.get("low") is None
                       else f"{r['low']:,}~{r['high']:,}"),
        "재현율@5(엄격~느슨)": r.get("recall", "해당 없음"),
        "다중 홉 완전 재현": r.get("full", "해당 없음"),
        "정답률": r.get("accuracy", "-"), "모름": r.get("unknown", "-"),
        "오답": r.get("wrong", "-"), "질문당 넣은 토큰": r.get("tokens", "-"),
        "만들기(한 번)": r.get("index", "-"),
        "1,000문항당 API": r.get("fee", "-"),
        "설명 가능성": r.get("explain", "-"),
        "판정": r.get("verdict", "-"),
        "사람이 전부 찾기 대비": r.get("vs_all", "-")} for r in rows],
        columns=RAG_COLUMNS)
    show(table)
    return table


def answer_row_of(name, kind, table, explain):
    """비교표 한 줄(답 3회): 가운데 회차 비용, 범위, 정답률·모름·오답"""
    runs = run_scores(table)
    middle = middle_run(table)
    main = runs[runs["run"] == middle].iloc[0]
    return {"name": name, "kind": kind, "cost": int(main["cost"]),
            "low": int(runs["cost"].min()), "high": int(runs["cost"].max()),
            "run": middle, "accuracy": f"{main['정답률']:.1%}",
            "unknown": int(main["모름"]), "wrong": int(main["오답"]),
            "tokens": f"{main['tokens']:,.0f}",
            "fee": f"약 {main['api_won'] * 1000:,.0f}원",
            "explain": explain}


def recall_text(questions, results_list):
    """재현율@5 칸: 엄격~느슨(여러 벌이면 가장 낮은~가장 높은)"""
    values = [mean_recall(questions, r, rule) for r in results_list
              for rule in ("strict", "loose")]
    return f"{min(values):.3f}~{max(values):.3f}"


# --- 그림 ----------------------------------------------------------------

def draw_graph(graph, ax, title, labels=None, color="#7a5af5"):
    """networkx 그래프 한 판(글자는 labels만, 없으면 노드 이름)"""
    import matplotlib.pyplot as plt
    import networkx as nx

    spot = nx.spring_layout(graph, seed=config.SEED)
    nx.draw_networkx_edges(graph, spot, ax=ax, alpha=0.3,
                           arrows=False, width=0.8)
    nx.draw_networkx_nodes(graph, spot, ax=ax, node_size=60,
                           node_color=color, alpha=0.8)
    names = labels if labels is not None else {
        n: graph.nodes[n].get("name", n) for n in graph}
    # networkx는 글꼴을 따로 정하므로 한글 글꼴을 넘긴다
    nx.draw_networkx_labels(graph, spot, names, ax=ax, font_size=8,
                            font_family=plt.rcParams["font.family"])
    ax.set_title(title)
    ax.axis("off")


def around(graph, center, hops=1):
    """center에서 hops 안의 노드만 남긴 그래프(방향 무시)"""
    import networkx as nx

    plain = graph.to_undirected(as_view=True)
    near = nx.single_source_shortest_path_length(plain, center,
                                                 cutoff=hops)
    keep = sorted(near)            # 실행마다 그림 배치가 같도록 순서 고정
    small = graph.__class__()
    small.add_nodes_from((n, graph.nodes[n]) for n in keep)
    part = graph.subgraph(keep)
    if part.is_multigraph():
        edges = sorted(part.edges(keys=True, data=True),
                       key=lambda e: (e[0], e[1], str(e[2])))
    else:
        edges = sorted(part.edges(data=True), key=lambda e: (e[0], e[1]))
    small.add_edges_from(edges)
    return small


def recall_bars(by_method, title):
    """질문 유형별 재현율@5 막대(방법마다 명도·빗금이 다름)"""
    import matplotlib.pyplot as plt

    table = pd.DataFrame(by_method)
    # 흑백 인쇄에서도 갈리게 진한 색·옅은 색·빗금 순으로 칠한다
    looks = [("#3d2a99", ""), ("#c4b5fd", ""), ("white", "///")]
    looks = looks[:len(table.columns)]
    ax = table.plot.bar(figsize=(7, 3.5), rot=0, width=0.8,
                        color=[fill for fill, _ in looks],
                        edgecolor="#3d2a99")
    for bars, (_, hatch) in zip(ax.containers, looks):
        for bar in bars:
            bar.set_hatch(hatch)
    ax.set_ylim(0, 1)
    ax.set_ylabel("재현율@5(엄격)")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.show()


def cost_bars(rows, baseline, title):
    """1,000문항당 가정 비용 막대 + 사람 기준선, 오른쪽에 넣은 토큰"""
    import matplotlib.pyplot as plt

    names = [r["name"] for r in rows]
    costs = [r["cost"] / 10_000 for r in rows]
    tokens = [float(str(r["tokens"]).replace(",", "")) for r in rows]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [3, 1]})
    left.barh(names, costs, color="#7a5af5")
    left.errorbar(costs, names, fmt="none", ecolor="black",
                  xerr=[[c - r["low"] / 10_000 for c, r in zip(costs, rows)],
                        [r["high"] / 10_000 - c for c, r in zip(costs, rows)]])
    left.axvline(baseline / 10_000, color="gray", linestyle="--",
                 label="사람이 전부 직접 찾기")
    left.legend(loc="lower right")
    left.set_xlabel("1,000문항당 가정 비용(만 원, 막대 끝 선은 답 3회 범위)")
    left.invert_yaxis()
    left.set_title(title)
    right.barh(names, tokens, color="#c9bdfb")
    right.set_xscale("log")
    right.set_xlabel("질문당 넣은 토큰(로그)")
    right.set_yticks([])
    right.invert_yaxis()
    plt.show()


# --- 판정 기록 -----------------------------------------------------------
PART_NAME = "더 나아가기"  # 11장은 부에 넣지 않은 독립 장


def data_versions():
    """문서·질문 판(sha256 앞 12자리)"""
    folder = config.DOCS_FOLDER
    docs = "".join(d["text"] for d in load_docs())
    questions = (folder / "questions.jsonl").read_bytes()
    return {"문서 sha256": sha(docs)[:12],
            "질문 sha256": hashlib.sha256(questions).hexdigest()[:12]}


def record_rag_verdict(table, verdict, interview, **kwargs):
    """verdicts.jsonl에 11장 줄을 쓴다(부 번호 없음, 부 이름 칸을 더함)"""
    with contextlib.redirect_stdout(io.StringIO()):
        record = record_verdict(None, 11, table, verdict, interview,
                                **kwargs)
    path = config.SAVED_DIR / VERDICT_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    record["part_name"] = PART_NAME
    lines[-1] = json.dumps(record, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"판정 기록: {path.name} {len(lines)}줄째({PART_NAME} 11장)")
    return record
