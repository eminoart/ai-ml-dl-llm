"""11장 데이터 만들기·확인(개발자 스크립트, 독자는 쓰지 않음)

  python make_data.py check     # 사실 표 ↔ 문서, 질문 세트 규칙 확인
  python make_data.py build     # questions.yaml → questions.jsonl
  python make_data.py stats     # 문서·문단·글자 수, 질문 유형 표
  python make_data.py overlap   # 질문–근거 문단 낱말 겹침(kiwipiepy)
  python make_data.py sample    # 작가 확인용 표본 _review/sample.md

문서(data/docs)는 사실 표(data/facts.yaml)를 보고 책 팀이 AI(Claude)
도움으로 쓴 가상 문서다. 질문은 사실 표에서 뽑아 다른 말로 썼다.
"""
import json
import statistics
import sys
from pathlib import Path

import yaml

from review_kit import config
from review_kit import retrieval as rt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SOURCE = DATA / "questions.yaml"
OUT = DATA / "questions.jsonl"
SAMPLE = HERE / "_review" / "sample.md"

# 유형별 질문 수(E5): (예시, 채점)
EXPECTED = {"단일 홉": (6, 24), "다중 홉": (6, 24), "비교": (3, 12),
            "전체": (2, 8), "답 없음": (3, 12)}
# 채점 80 안의 세부 수(E5·E6)
EXPECTED_SUB = {"제품 코드": 6, "바꿔 말함": 6, "2홉": 16, "3홉": 8}
EXPECTED_TRAP = {"BM25": 6, "벡터": 6, "그래프": 6, "모두": 4}
FIELDS = ("id", "split", "type", "sub", "trap", "question", "answers",
          "wrong", "items", "facts", "strict", "loose")
# 작가 확인 표본(결정 170): 채점 질문 20개(유형 비율대로, 함정·세부
# 유형이 고루 들게 고름), 문서 3개(규정·프로젝트·회의록)
SAMPLE_IDS = ("q001", "q009", "q015", "q020", "q023", "q029",  # 단일 홉
              "q031", "q033", "q045", "q051", "q054", "q058",  # 다중 홉
              "q063", "q067", "q071", "q078", "q081",  # 비교·전체
              "q087", "q092", "q094")  # 답 없음
SAMPLE_DOCS = ("rule-as-2026", "proj-aqua", "meet-2026-04-08")


def load_all():
    docs = rt.load_docs()
    return docs, rt.split_passages(docs), rt.load_facts()


def read_source(path=SOURCE):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_rows(source, facts):
    """질문 원본에 근거 문단(엄격·느슨)을 붙여 jsonl 줄로 만든다"""
    rows = []
    for item in source:
        strict, loose = rt.evidence(item.get("facts", []), facts)
        row = {"sub": "", "trap": "", "answers": [], "wrong": [],
               "items": [], "facts": [], **item,
               "strict": strict, "loose": loose}
        row.pop("absent", None)
        rows.append({key: row[key] for key in FIELDS})
    return rows


def jsonl_text(rows):
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    return "\n".join(lines) + "\n"


def count_problems(source):
    """유형·세부·함정 수가 정한 값과 다르면 문제 한 줄씩"""
    problems = []
    for qtype, (n_ex, n_test) in EXPECTED.items():
        for split, want in (("예시", n_ex), ("채점", n_test)):
            got = sum(q["type"] == qtype and q["split"] == split
                      for q in source)
            if got != want:
                problems.append(f"{split} {qtype}: {got}개(정한 값 {want})")
    test = [q for q in source if q["split"] == "채점"]
    for key, table in (("sub", EXPECTED_SUB), ("trap", EXPECTED_TRAP)):
        for name, want in table.items():
            got = sum(q.get(key) == name for q in test)
            if got != want:
                problems.append(f"채점 {key} {name}: {got}개(정한 값 {want})")
    return problems


def question_problems(source, facts, passages):
    """질문 세트 규칙(E5·E7·E8): 문제 한 줄씩, 없으면 빈 목록"""
    problems = count_problems(source)
    known = rt.fact_table(facts)
    side = {}
    ids = [q["id"] for q in source]
    if len(ids) != len(set(ids)):
        problems.append("질문 ID가 겹침")
    for q in source:
        for fid in q.get("facts", []):
            if fid not in known:
                problems.append(f"{q['id']}: 없는 사실 {fid}")
            elif side.setdefault(fid, q["split"]) != q["split"]:
                problems.append(f"{q['id']}: 사실 {fid}가 예시·채점 양쪽")
        problems += answer_problems(q)
        for words in q.get("absent", []):
            hit = [p["id"] for p in passages if rt.holds(p, words)]
            if hit:
                problems.append(f"{q['id']}: {words}가 {hit}에 있음")
    return problems


def answer_problems(q):
    """질문 유형마다 있어야 할 칸"""
    if q["type"] == "답 없음":
        ok = not q.get("facts") and q.get("absent")
        return [] if ok else [f"{q['id']}: 답 없음 질문의 칸이 맞지 않음"]
    if q["type"] == "전체":
        ok = len(q.get("items", [])) == 3 and len(q["facts"]) == 3
        return [] if ok else [f"{q['id']}: 전체 질문은 항목·사실 3개"]
    hops = {"2홉": 2, "3홉": 3}.get(q.get("sub"))
    if not q.get("answers"):
        return [f"{q['id']}: 정답이 없음"]
    if hops and len(q["facts"]) != hops:
        return [f"{q['id']}: {q['sub']}인데 사실 {len(q['facts'])}개"]
    return []


def answers_in_evidence(rows, passages, facts):
    """정답 말이 느슨 근거 문단(문서 제목 포함) 어딘가에 실제로 있나

    계산해야 나오는 답이 있는 비교·전체 유형은 빼고 본다
    """
    table = rt.passage_table(passages)
    missing = []
    for q in rows:
        if q["type"] not in ("단일 홉", "다중 홉"):
            continue
        text = rt.normalize(" ".join(
            table[pid]["title"] + table[pid]["text"]
            for g in q["loose"] for pid in g))
        if not rt.has_any(text, q["answers"]):
            missing.append(q["id"])
    return missing


def check():
    docs, passages, facts = load_all()
    source = read_source()
    problems = rt.check_facts(facts, passages)
    problems += question_problems(source, facts, passages)
    sizes = [len(p["text"]) for p in passages]
    print(f"문서 {len(docs)}개 · 문단 {len(passages)}개 "
          f"({min(sizes)}~{max(sizes)}자) · 사실 {len(facts)}개 "
          f"· 질문 {len(source)}개")
    rows = build_rows(source, facts)
    if OUT.exists() and OUT.read_text(encoding="utf-8") != jsonl_text(rows):
        problems.append("questions.jsonl이 원본과 다름: build 다시 실행")
    for line in problems:
        print("문제:", line)
    print("확인 끝: 문제 없음" if not problems else f"문제 {len(problems)}건")
    return not problems


def build():
    _, _, facts = load_all()
    rows = build_rows(read_source(), facts)
    OUT.write_text(jsonl_text(rows), encoding="utf-8")
    print(f"{OUT.name}: {len(rows)}줄")


def stats():
    docs, passages, facts = load_all()
    rows = rt.load_questions()
    kinds = {}
    for doc in docs:
        kind = doc["doc"].split("-")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    linked = sum(bool(rt.wikilinks(d["text"])) for d in docs)
    chars = sum(len(p["text"]) for p in passages)
    print(f"문서 {len(docs)}개 {kinds} · 위키링크 있는 문서 {linked}개")
    print(f"문단 {len(passages)}개 · 문단 글자 합 {chars:,}자 "
          f"(문서 파일 합 {sum(len(d['text']) for d in docs):,}자)")
    for split in ("예시", "채점"):
        part = [q for q in rows if q["split"] == split]
        print(split, len(part), rt.type_counts(part))


def overlap():
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    _, passages, _ = load_all()
    rows = rt.load_questions()
    groups = {}
    for q in rows:
        if q["type"] == "답 없음":
            continue
        name = q["type"] + (f"·{q['sub']}" if q["sub"] else "")
        pair = [rt.word_overlap(q, passages, kiwi, title)
                for title in (False, True)]
        groups.setdefault(name, []).append(pair)
    print("질문 내용어 가운데 엄격 근거 문단에도 나오는 비율(kiwipiepy)")
    print("문단만 / 문단 앞에 문서 제목을 붙이면")
    print(f"{'유형':<12}{'문항':>4}{'평균':>6}{'최소':>6}{'최대':>6}"
          f"{'제목+':>7}")
    every = []
    for name, pairs in groups.items():
        every += pairs
        plain = [p[0] for p in pairs]
        print(f"{name:<12}{len(pairs):>4}{statistics.mean(plain):>6.2f}"
              f"{min(plain):>6.2f}{max(plain):>6.2f}"
              f"{statistics.mean(p[1] for p in pairs):>7.2f}")
    print(f"{'답 있는 질문':<12}{len(every):>4}"
          f"{statistics.mean(p[0] for p in every):>6.2f}{'':>12}"
          f"{statistics.mean(p[1] for p in every):>7.2f}")


def sample_questions(rows):
    """작가가 볼 채점 질문 20개(SAMPLE_IDS 순서)"""
    by_id = {q["id"]: q for q in rows}
    return [by_id[i] for i in SAMPLE_IDS]


def answer_text(q):
    if q["type"] == "답 없음":
        return "모름(문서에 없음)"
    if q["type"] == "전체":
        return " / ".join("·".join(item) for item in q["items"])
    return " / ".join(q["answers"])


def sample_text():
    """작가 확인 표본 글(sample.md 내용)"""
    docs, _, _ = load_all()
    rows = rt.load_questions()
    lines = ["# 11장 작가 확인용 표본(결정 170)", "",
             "책 팀이 AI(Claude) 도움으로 쓴 가상 사내 문서·질문입니다. "
             "'현실 회사에 있을 법한가'만 봐 주세요.", "",
             "## 질문 20개(채점 질문에서 유형별로)", "",
             "| ID | 유형 | 함정 | 질문 | 정답 | 엄격 근거 문단 |",
             "|---|---|---|---|---|---|"]
    for q in sample_questions(rows):
        kind = q["type"] + (f"·{q['sub']}" if q["sub"] else "")
        ids = ", ".join(pid for g in q["strict"] for pid in g) or "-"
        lines.append(f"| {q['id']} | {kind} | {q['trap'] or '-'} | "
                     f"{q['question']} | {answer_text(q)} | {ids} |")
    lines += ["", "## 문서 3개 전문", ""]
    by_name = {d["doc"]: d for d in docs}
    for name in SAMPLE_DOCS:
        lines += [f"### `{name}.md`", "", "```markdown",
                  by_name[name]["text"].rstrip(), "```", ""]
    return "\n".join(lines)


def sample():
    SAMPLE.parent.mkdir(exist_ok=True)
    SAMPLE.write_text(sample_text(), encoding="utf-8")
    print(f"{SAMPLE.relative_to(HERE)}: 질문 20 · 문서 3")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    actions = {"check": check, "build": build, "stats": stats,
               "overlap": overlap, "sample": sample}
    result = actions[command]()
    sys.exit(0 if result is not False else 1)
