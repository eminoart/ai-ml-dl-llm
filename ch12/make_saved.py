"""11장 찾은 문단 저장(저자용, 독자는 실행하지 않는다)

  python make_saved.py search   # BM25·벡터·위키링크·그래프 찾은 문단
질문 100개 모두의 상위 5개 문단을 saved/ch11-search.csv에 쓴다. 벡터
검색은 e5-small(약 470MB)을 받는다. 그래프는 저장 응답 트리플
(saved/llm/ch11-triples.jsonl, make_llm_saved.py triples)이 있을 때만.
셀 c06·c08·c12·c13이 같은 함수로 다시 찾아 저장본과 견준다
"""
import sys

from kiwipiepy import Kiwi

from review_kit import retrieval as rt


def keyword_and_vector(passages, questions):
    kiwi = Kiwi()
    index = rt.bm25_index(passages, kiwi)
    rows, full = [], {}
    for q in questions:
        full[q["id"]] = rt.bm25_search(index, passages, q["question"],
                                       kiwi, k=len(passages))
    rows += rt.search_rows("bm25", {i: f[:5] for i, f in full.items()})
    links = rt.wikilink_graph(rt.load_docs())
    rows += rt.search_rows("wikilink", {
        i: rt.wikilink_search(links, f, passages)
        for i, f in full.items()})
    model = rt.load_e5()
    texts = [rt.passage_input(p) for p in passages]
    asked = [q["question"] for q in questions]
    for method, (qp, pp) in {"vector": ("query: ", "passage: "),
                             "vector-plain": ("", "")}.items():
        pvecs = rt.embed_texts(model, texts, prefix=pp)
        qvecs = rt.embed_texts(model, asked, prefix=qp)
        rows += rt.search_rows(method, {
            q["id"]: rt.vector_search(v, pvecs, passages)
            for q, v in zip(questions, qvecs)})
    return rows


def graph_rows(passages, questions):
    if not rt.cache_path(rt.TRIPLE_CACHE).exists():
        print("트리플 저장 응답 없음: 그래프는 건너뜀")
        return []
    rows = []
    for run, table in enumerate(rt.read_triples(passages), 1):
        graph = rt.build_graph(table.to_dict("records"))
        rows += rt.search_rows("graph", {
            q["id"]: rt.graph_search(
                graph, rt.link_entities(q["question"], graph), passages)
            for q in questions}, run)
    return rows


def make_search():
    passages = rt.split_passages(rt.load_docs())
    questions = rt.load_questions()
    rows = keyword_and_vector(passages, questions)
    rows += graph_rows(passages, questions)
    rt.keep_search(rows)


if __name__ == "__main__":
    {"search": make_search}[sys.argv[1]]()
