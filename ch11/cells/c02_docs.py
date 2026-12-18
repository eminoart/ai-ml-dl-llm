# c02_docs
import pandas as pd
from review_kit import config, use_korean_font
from review_kit import retrieval as rt
from review_kit.report import show

use_korean_font()  # 그림의 한글이 보이게
# 책이 만든 가상 회사 '솔바람가전'의 사내 문서(마크다운 40개)
docs = rt.load_docs()
kinds = {"rule": "규정", "spec": "제품 사양", "org": "조직",
         "proj": "프로젝트 기록", "meet": "회의록"}
table = pd.DataFrame({
    "문서": [d["doc"] for d in docs],
    "종류": [kinds[d["doc"].split("-")[0]] for d in docs],
    "제목": [d["title"] for d in docs],
    "위키링크": [len(rt.wikilinks(d["text"])) for d in docs]})
linked = int((table["위키링크"] > 0).sum())
print(f"문서 {len(docs)}개 · 위키링크가 있는 문서 {linked}개 · "
      f"파일 글자 {sum(len(d['text']) for d in docs):,}자")
show(table.groupby("종류", sort=False).size().rename("문서 수")
     .reset_index())
show(table.head(4))
