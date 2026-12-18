"""12장 판정 모으기: 종합 표·판정 지도·보고서 README·공개 전 점검

새로 재거나 부르지 않는다. 3~11장이 남긴 판정 기록(verdicts.jsonl)을
읽어 결과 말(result)을 지표 방향에 맞춰 이김·흔들림 안·짐으로 옮기고
보여 주기만 한다. 줄 사이를 견주는 열(합계·평균·순위)은 만들지 않는다
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .compare import read_verdicts

COST = "1,000건당 가정 비용(원)"


def spec(chapter, task, question, metric, base, base_row, data, slots,
         scenario=None, people=None, wait=None, higher=False, when=None):
    """종합 표 한 줄의 틀. slots: (칸, 판정 번호, 고를 때 이름, 방법)

    방법: 그 칸에서 실제로 견준 방법의 짧은 이름(기록의 방법 이름에서)

    people: (사람 대비 판정 번호들, 다시 잴 일)
    higher: 주 지표가 클수록 좋은가(기록의 higher_is_better와 대조)
    when: 고른 방법 뒤에 붙일 짧은 조건(그 장 '다시 볼 조건'을 줄임)
    """
    return dict(key=(chapter, scenario), task=task, question=question,
                metric=metric, base=base, base_row=base_row, data=data,
                slots=slots, people=people, wait=wait, higher=higher,
                when=when)


# 판정 질문은 장 제목 물음 그대로(9장 둘·11장은 바뀐 판정 질문)
ROWS = [
    spec(3, "구매 예측(3장)", "구매 예측에 딥러닝·LLM이 필요한가", COST,
         "랜덤 포레스트", "전통 ML(랜덤 포레스트(깊이 10))", "공개",
         [("딥러닝", 0, "MLP", "MLP"),
          ("LLM", 1, "LLM", "제미나이 few-shot")]),
    spec(5, "웨이퍼 8종 분류(5장)",
         "불량 웨이퍼를 골라내는 데 딥러닝이 필요한가",
         "결함 8종 평균 재현율", "손 특징",
         "전통 ML(손 특징 + 부스팅(무게 반비례))", "공개",
         [("딥러닝", 0, "작은 CNN", "작은 CNN"),
          ("LLM", 2, "LLM", "제미나이 이미지")], "8종 분류",
         higher=True, when="재검 비용 크면 다시 봄"),
    spec(5, "웨이퍼 새 불량(5장)", "새 불량은 LLM에게 그림만 보여 주면 될까",
         "Donut 재현율", "손 특징(예시 1장)", None, "공개",
         [("LLM", 0, "LLM(사람 재검)", "few-shot")], "새 불량", higher=True),
    spec(7, "불만 리뷰(7장)", "리뷰 수만 건, LLM에게 맡길 만한가", COST,
         "형태소 TF-IDF", "형태소 단위 TF-IDF + 로지스틱", "공개",
         [("딥러닝", 0, "미세 조정", "KoELECTRA-small"),
          ("LLM", 1, "LLM", "제미나이 few-shot")]),
    spec(8, "ARS 예/아니요(8장)",
         "'예'와 '아니요'를 알아듣는 데 딥러닝이 필요한가", COST,
         "MFCC", "MFCC + 로지스틱 회귀", "공개(영어 낭독)",
         [("딥러닝", 0, "wav2vec2", "wav2vec2-base"),
          ("LLM", 1, "LLM", "제미나이")]),
    spec(9, "통화 받아쓰기(9장)", "이 일에 큰 모델(LLM)이 정말 필요한가, "
         "작은 전용 모델로 충분한가?", "CER 정규화 후(%)", "whisper-tiny",
         "whisper-tiny", "공개 낭독 음성(작가 녹음 대기)",
         [("딥러닝", 0, "whisper-small", "whisper-small"),
          ("LLM", 2, "제미나이", "제미나이")],
         wait=("recording", "공개 낭독 음성 기준")),
    spec(9, "안내 합성 음성(9장)",
         "사람에게 들려줘도 되는가, 그걸 무엇으로 확인했나?",
         "되돌려 받아쓰기 CER(%)", "청취 평가(사람)", None, "책의 안내 문장",
         [("딥러닝", None, "Supertonic 3(F1)", "Supertonic 3(F1)"),
          ("LLM", None, "제미나이 TTS(Kore)", "제미나이 TTS(Kore)")],
         "합성 음성(TTS)", wait=("listening", "청취 대기")),
    spec(10, "위험 장면 찾기(10장)", "위험 장면을 찾는 데 영상 LLM이 필요한가",
         "영상 1시간당 가정 비용(원)", "움직임 규칙",
         "움직임 규칙(프레임 차이)", "합성 창고 영상",
         [("딥러닝", 0, "임베딩", "ResNet-18 임베딩"),
          ("LLM", 1, "영상 LLM", "제미나이 영상")],
         people=([2, 3, 4], "실제 영상으로 다시 재기")),
    spec(11, "사내 문서 질문(11장)", "이 일에 지식그래프(가장 무거운 "
         "검색)까지 정말 필요한가, 키워드·벡터 검색으로 충분한가?",
         "1,000문항당 가정 비용(원)", "BM25", "키워드 BM25 + 형태소",
         "가상 사내 문서",
         [("딥러닝", 0, "벡터", "벡터 e5-small"),
          ("LLM", 1, "지식그래프", "지식그래프")],
         people=([3, 4, 5], "실제 문서로 다시 재기")),
]
OUT_OF_VERDICT = {11: "문서 전부 넣기(판정 밖)"}  # 비교용 줄, 판정 밖
COLUMNS = ["의뢰(장)", "판정 질문", "주 지표(단위)", "기준 방법", "딥러닝",
           "LLM", "사람 대비", "고른 방법", "다시 볼 조건", "근거 숫자",
           "데이터", "상태", "출처"]
COLUMN_NOTE = ("칸: 딥러닝·LLM 칸은 근거 숫자에 적은 그 장의 방법 · 9장 "
               "받아쓰기 딥러닝은 small 대 tiny, LLM은 제미나이 대 small "
               "· 사람 대비 = 10·11장 사람이 전부 하는 기준선과 견준 결과")


NOTE_NO = re.compile(r"\(결정 \d+\)")  # 기록 속 책 내부 번호는 보고서에 싣지 않음


def ro(word):
    """받침에 따라 '으로'/'로'(ㄹ 받침은 '로')"""
    code = ord(word[-1]) - 0xAC00
    has = 0 <= code < 11172 and code % 28 not in (0, 8)
    return word + ("으로" if has else "로")


def outcome(check):
    """결과 말(result)을 지표 방향에 맞춰 이김·흔들림 안·짐으로

    result만 읽는다(overlap_result·within_result는 보조 근거)
    """
    result = check["result"]
    if result == "흔들림 안":
        return result
    if result not in ("범위를 넘어 높음", "범위를 넘어 낮음"):
        raise ValueError(f"모르는 결과 말: {result}")
    higher = result == "범위를 넘어 높음"
    better = higher == bool(check.get("higher_is_better"))
    return "이김" if better else "짐"


def judged(check, higher):
    """지표 방향이 틀 값과 같은지 확인한 뒤 outcome"""
    if bool(check.get("higher_is_better")) != higher:
        raise ValueError(f"지표 방향이 틀과 다름: {check['method']}")
    return outcome(check)


def text(value):
    """칸 숫자를 그 장 표기대로: 정수는 쉼표, 소수는 셋째 자리"""
    if isinstance(value, float):
        return f"{value:.3f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def table_value(table, name, column):
    """그 장 비교표에서 한 방법의 주 지표 칸"""
    for line in table:
        if line.get("방법", line.get("모델")) == name:
            return text(line[column])
    return None


def slot_cell(part, column, slot, higher=False):
    """딥러닝·LLM 칸 하나 → (결과, 근거 글, 지도에 쓸 숫자)"""
    _, pick, name, _ = slot
    if pick is None:  # 9장 합성 음성: 판정 없이 청취를 기다림
        value = table_value(part["table"], name, column)
        return "대기", value, value
    check = part["checks"][pick]
    value = table_value(part["table"], check["method"], column)
    if value is None:  # 표가 없는 갈래(5장 새 불량)는 3회 범위
        value = f"{text(check['low'])}~{text(check['high'])}"
    if "base_same" in check:  # 표본으로만 잰 방법: 같은 표본 기준과
        word = check.get("count_word", "건")
        return judged(check, higher), value, (
            f"{value}(같은 {check['same_n']:,}{word} 기준 "
            f"{text(check['base_same'])})")
    return judged(check, higher), value, value


def summary_row(record, row_spec):
    """판정 기록 한 줄(과 갈래)에서 종합 표 한 줄을 만든다"""
    part, name = dict(record), row_spec["key"][1]
    for scenario in record.get("scenarios", []):
        if scenario["scenario"] == name:
            # 갈래의 판정·표가 우선. 판정이 없는 갈래(9장 합성 음성)는 빈 목록
            part = {**record, "checks": [], **scenario}
    column, base_row = row_spec["metric"], row_spec["base_row"]
    own = part["table"] is not record["table"]  # 갈래에 따로 쓴 표
    data = record["data"]
    if name in record.get("assumptions", {}):  # 5장 새 불량: 잰 맵
        data += f" · {record['assumptions'][name]}"
    row = {"의뢰(장)": row_spec["task"], "판정 질문": row_spec["question"],
           "주 지표(단위)": column, "기준 방법": row_spec["base"],
           "딥러닝": "해당 없음", "LLM": "해당 없음", "사람 대비": "-",
           "데이터": row_spec["data"], "상태": "최종", "출처": "책 저장본",
           "_chapter": record["chapter"], "_part": part,
           "_data": NOTE_NO.sub("", f"{data} ({row_spec['data']})"),
           # 기준 줄도 따로 쓴 표도 없는 갈래(5장 새 불량)는 표를 싣지 않음
           "_table": part["table"] if own or base_row else None}
    if own:
        row["_data"] = row_spec["data"]
    evidence, chosen = [], row_spec["base"]
    if base_row:  # 기준 줄이 표에 없는 갈래는 같은 표본 기준만 쓴다
        base = table_value(record["table"], base_row, column)
        evidence.append(f"기준 {base}")
    # 두 칸이 모두 이기면 LLM 칸(뒤 칸)이 남는다. 그때 LLM 칸은
    # 딥러닝 칸과 견준 판정이어야 한다(9장: 제미나이 대 small)
    for slot in row_spec["slots"]:
        result, value, said = slot_cell(part, column, slot,
                                        row_spec["higher"])
        row[slot[0]], row[f"_{slot[0]} 숫자"] = result, value
        row[f"_{slot[0]} 방법"] = slot[3]  # 그 장에서 견준 방법
        evidence.append(f"{slot[0]} {slot[3]} {said}")
        chosen = slot[2] if result == "이김" else chosen
        if slot[1] is not None:  # 규칙 표기를 그대로 읽으면 안 되는 칸
            row[f"_{slot[0]} 주의"] = part["checks"][slot[1]].get(
                "caveat")
    if record["chapter"] in OUT_OF_VERDICT:
        name = OUT_OF_VERDICT[record["chapter"]]
        evidence.append("(판정 밖) 전부 넣기 "
                        + table_value(record["table"], name, column))
    if row_spec["people"]:
        picks, again = row_spec["people"]
        found = {judged(part["checks"][i], False) for i in picks}
        row["사람 대비"] = ("세 방법 모두 " + found.pop()
                         if len(found) == 1 else "갈림")
        if row["사람 대비"].endswith("짐"):
            chosen = f"사람이 계속 봄({again})"
        elif row["사람 대비"].endswith("흔들림 안"):
            chosen = f"정하지 않음({again})"
    wait = row_spec["wait"]
    if wait and record.get("assumptions", {}).get(wait[0]) == "대기":
        row["상태"] = wait[1]
    if row["LLM"] == "대기":
        chosen = "대기"
    if row_spec["when"]:
        chosen = f"{chosen}({row_spec['when']})"
    row["고른 방법"], row["근거 숫자"] = chosen, " · ".join(evidence)
    row["다시 볼 조건"] = part.get("revisit") or "-"
    return row


def is_blank(value):
    """표로 읽을 때 없는 칸이 NaN이 된다"""
    return isinstance(value, float) and pd.isna(value)


def summary_rows(verdicts):
    """판정 기록을 종합 표 줄(dict 목록)로. 중간 판정(4·6장)은 뺀다"""
    if isinstance(verdicts, pd.DataFrame):  # read_verdicts 결과
        verdicts = [{k: v for k, v in r.items() if not is_blank(v)}
                    for r in verdicts.to_dict(orient="records")]
    finals = {r["chapter"]: r for r in verdicts
              if r.get("stage") != "중간"}
    return [summary_row(finals[s["key"][0]], s) for s in ROWS
            if s["key"][0] in finals]


def chapter_text(chapters):
    """[3, 5, 7, 8, 9] → '3·5·7~9장'"""
    runs = []
    for n in sorted(set(chapters)):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return "·".join(f"{a}" if a == b else f"{a}~{b}" for a, b in runs) + "장"


def summary_table(rows, read=None, mine=None):
    """종합 표. read: 읽은 장 번호 목록(None이면 전부)

    mine: 내가 돌린 판정 기록 경로(하나 또는 목록). 책 저장본과
    다른 줄만 바꿔 끼우고 출처를 '내 실행'으로 적는다
    """
    rows = [dict(row) for row in rows]
    book = {row["의뢰(장)"]: row["_part"] for row in rows}
    paths = [mine] if isinstance(mine, (str, Path)) else (mine or [])
    for path in paths:
        for new in summary_rows(read_verdicts(Path(path))):
            if new["_part"] != book.get(new["의뢰(장)"]):  # 다시 돌린 줄
                new["출처"] = "내 실행"
                rows = [new if r["의뢰(장)"] == new["의뢰(장)"] else r
                        for r in rows]
    for row in rows:
        if read is not None and row["_chapter"] not in read:
            row["출처"] += "(안 읽음)"
    table = pd.DataFrame(rows)
    dates = sorted(row["_part"].get("date", "") for row in rows)
    last = dates[-1] if dates[0][:4] != dates[-1][:4] else dates[-1][5:]
    chapters = [int(row["_chapter"]) for row in rows]
    table.attrs["small"] = (
        f"n=판정 {len(rows)}줄({chapter_text(chapters)}) · 실행 "
        f"{dates[0]}~{last} · 숫자는 그 장 단위라 줄끼리 견주지 "
        "않음 · 모델·버전은 각 장 표 아래 작은 줄과 code/versions.md")
    return table


def has_caveat(row, kind):
    """그 칸에 '규칙 표기를 그대로 읽으면 안 되는 이유'가 있는가"""
    note = row.get(f"_{kind} 주의")
    return isinstance(note, str) and bool(note)


CAVEAT_HEAD = "*: 규칙 표기와 본문 해석이 다름"


def caveat_lines(table, kinds=("딥러닝", "LLM")):
    """지도 아래에 찍을 '*' 칸 설명(장별 한 줄)"""
    lines = []
    for _, row in table.iterrows():
        for kind in kinds:
            if has_caveat(row, kind):
                lines.append(f"{CAVEAT_HEAD} — {row['의뢰(장)']} "
                             f"{kind}: {row[f'_{kind} 주의']}")
    return lines


COLORS = {"이김": "#7a5af5", "흔들림 안": "#d9d9d9", "짐": "#f6c9a8",
          "해당 없음": "#ffffff", "대기": "#ffffff"}


def verdict_map(table, title="어디서 값을 했나(이 책의 데이터·가정에서)"):
    """판정 지도: 줄 = 의뢰, 칸 = 딥러닝·LLM, 색 = 판정 결과"""
    kinds = ["딥러닝", "LLM"]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(table) + 1.2))
    for y, (_, row) in enumerate(table.iterrows()):
        for x, kind in enumerate(kinds):
            result = row[kind]
            ax.add_patch(plt.Rectangle(
                (x, y), 0.96, 0.92, color=COLORS[result],
                ec="#888888", hatch="//" if result == "대기" else None))
            value = row.get(f"_{kind} 숫자")
            mark = result + ("*" if has_caveat(row, kind) else "")
            label = mark  # 판정이 없는 칸은 결과 말만
            if not is_blank(value):  # 그 장에서 견준 방법과 숫자
                label += f"\n{row[f'_{kind} 방법']} {value}"
            ax.text(x + 0.48, y + 0.46, label, ha="center", va="center",
                    fontsize=9, color="white" if result == "이김"
                    else "black")
    ax.set_xlim(0, len(kinds))
    ax.set_ylim(len(table), 0)
    ax.set_xticks([0.48, 1.48], kinds)
    ax.set_yticks([y + 0.46 for y in range(len(table))],
                  [f"{t} · {d}" for t, d in zip(table["의뢰(장)"],
                                                 table["데이터"])])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, pad=36)
    shown = set(table["딥러닝"]) | set(table["LLM"])
    keys = [k for k in COLORS if k in shown]  # 그림에 나온 것만
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLORS[k],
                                     ec="#888888",
                                     hatch="//" if k == "대기" else None)
                       for k in keys], labels=keys, ncol=len(keys),
              loc="upper center", bbox_to_anchor=(0.5, 0), frameon=False)
    notes = caveat_lines(table)
    small = "칸 = 그 장에서 견준 방법 · 숫자는 그 장 단위 · 줄끼리 견주지 않음"
    if notes:
        small += " · *: 규칙 표기와 본문 해석이 다름(아래 줄)"
    fig.text(0.99, 0.01, small, ha="right", fontsize=8)
    fig.tight_layout()
    plt.show()
    for line in notes:
        print(line)


def markdown(table):
    """표를 마크다운으로(칸 안 '|'는 글자로 바꾼다)"""
    cells = [[text(v).replace("|", "/") for v in line]
             for line in table.itertuples(index=False)]
    head = list(map(str, table.columns))
    lines = [head, ["---"] * len(head), *cells]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


RULE = ("무거운 방법은 가벼운 방법을 흔들림 범위를 넘어 이겨야 씁니다.",
        "표본으로 잰 비교(7·8장 LLM)와 9~11장의 비교는 같은 건을 "
        "짝지어(10·11장은 층을 나눠) 다시 뽑아 차이의 95% 구간이 0을 "
        "품으면 이겼다고 할 수 없습니다.")
# 그 장 기록에 다시 뽑기 판정이 적힌 키(7·8장 '표본 평가', 9~11장
# '판정 규칙'). 3·5장은 이 판정을 하지 않아 규칙 첫 문장만 싣는다
RESAMPLE_KEYS = ("표본 평가", "판정 규칙")
WAIT_RULE = "사람 청취 평가를 본 뒤 정합니다(되돌려 받아쓰기는 글자 확인용)."
WRITE = "(직접 쓰세요: {})"


def section_rule(part):
    """절의 판정 규칙: 다시 뽑기를 한 장만 둘째 문장까지"""
    if not part["checks"]:
        return WAIT_RULE
    said = part.get("assumptions", {})
    if any(key in said for key in RESAMPLE_KEYS):
        return " ".join(RULE)
    return RULE[0]


def compare_block(row):
    """세 방법 비교: 그 장 표, 표가 없는 갈래는 근거 숫자 한 줄"""
    if row["_table"] is None:
        return ("**세 방법 비교**: 이 갈래는 따로 쓴 표가 없습니다. "
                f"근거 숫자 {row['근거 숫자']}")
    return "**세 방법 비교**\n\n" + markdown(pd.DataFrame(row["_table"]))


def verdict_block(verdict):
    """판정 칸: 세 마디(여러 줄)면 목록으로, 옛 한 줄이면 그대로"""
    lines = verdict.splitlines()
    if len(lines) == 1:
        return f"**판정 한 줄**: {verdict}"
    return "**판정 한 줄**\n\n" + "\n".join(f"- {x}" for x in lines)


def report_section(row):
    """보고서 README의 의뢰 한 절"""
    part = row["_part"]
    rule = section_rule(part)
    limits = [row["상태"]] if row["상태"] != "최종" else []
    if row["데이터"].startswith(("합성", "가상")):
        limits.append(f"{ro(row['데이터'])} 잰 결과")
    return "\n\n".join([
        f"## {row['의뢰(장)']}",
        f"**문제**: {part['task']}",
        f"**데이터**: {row['_data']} · 라이선스 "
        + WRITE.format("그 장 각주의 출처·조건") + " · 원 데이터 파일은 "
        "올리지 않고 받는 코드만 둡니다.",
        f"**기준 방법**: {row['기준 방법']} · 주 지표 "
        f"{row['주 지표(단위)']}",
        compare_block(row),
        f"<small>{row['출처']} · 실행 {part.get('date', '-')} · 표본 수·"
        "반복 범위는 그 장 표 아래 작은 줄</small>",
        f"**판정 규칙**: {rule}",
        verdict_block(part["verdict"]),
        "**한계**: " + " · ".join(limits + [WRITE.format(
            "가정 단가를 어디서 가져왔나, 실제 데이터로 다시 재야 하나")]),
        "**다음에 할 일**: " + WRITE.format("무엇을 다시 잴지 한 줄"),
        f"**면접 답변 한 줄**: {part['interview']}",
    ])


LICENSE_NOTE = (
    "이 저장소의 LICENSE는 내가 쓴 글·코드에만 적용됩니다. 데이터는 각 "
    "절 '데이터' 칸의 출처 조건을 따르고 원 파일은 올리지 않습니다. "
    "책 예제 코드를 함께 올릴 때는 예제 저장소의 LICENSE를 따르세요.")


def free_path(out):
    """이미 있는 README는 두고 README.new.md에 쓴다(직접 고친 칸 보호)"""
    if not out.exists():
        return out
    new = out.with_name(out.stem + ".new" + out.suffix)
    print(f"이미 있는 {out.name}는 그대로 둠 → {new.name}에 새 초안")
    return new


def report_readme(table, out, read=None):
    """모델 선택 보고서 README 초안: 맨 위 종합 표, 읽은 장마다 절"""
    out = free_path(Path(out))
    outside = sorted(set(read or []) - set(table["_chapter"]))
    if outside:
        print(f"종합 표에 없는 장 {outside}: 1·2장은 비교가 없고 "
              "4·6장은 중간 판정이라 절을 만들지 않음")
    picked = table[[read is None or c in read for c in table["_chapter"]]]
    parts = ["# 모델 선택 보고서", markdown(table[COLUMNS]),
             f"<small>{table.attrs.get('small', '')}</small>",
             "1·2장은 비교가 없어 표 밖입니다. '데이터 점검'과 '기준선' "
             "절이 1·2장 몫입니다.", LICENSE_NOTE]
    parts += [report_section(row) for _, row in picked.iterrows()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"보고서: {out} · 의뢰 절 {len(picked)}개")
    return out


MY_TRY_KEYS = ("장", "바꾼 조건", "결과", "내 판단", "한계")
MY_TRY_HINT = {"내 판단": "판정이 바뀌었나, 그래서 무엇을 고르나",
               "한계": "이 결과를 어디까지 믿나, 무엇으로 다시 재나"}
MY_TRY_HEAD = "## 내 실험"


def my_try_section(my_try):
    """'내 실험' 절: 앞 장 고쳐 보기에서 바꾼 조건 하나와 내 판단"""
    missing = [key for key in MY_TRY_KEYS if key not in my_try]
    if missing:
        raise ValueError(f"MY_TRY에 없는 칸: {missing}")
    lines = [f"{MY_TRY_HEAD}({my_try['장']}장 고쳐 보기)"]
    for key in MY_TRY_KEYS[1:]:
        said = str(my_try[key] or "").strip()  # 비우면 빈칸 안내
        if not said:
            said = WRITE.format(MY_TRY_HINT.get(key, key))
        lines.append(f"**{key}**: {said}")
    lines.append(f"<small>출처: 내가 쓴 것 · {my_try['장']}장 「고쳐 "
                 "보기」를 내가 돌린 결과와 내 판단(책 저장본 아님)</small>")
    return "\n\n".join(lines)


def add_my_try(path, my_try):
    """보고서 README 끝에 '내 실험' 절을 붙인다(다시 실행하면 바꿔 씀)"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다: c04 셀을 먼저 "
                                "실행하세요")
    text = path.read_text(encoding="utf-8")
    text = text.split(f"\n{MY_TRY_HEAD}(")[0].rstrip("\n")  # 옛 절은 뺌
    section = my_try_section(my_try)
    path.write_text(f"{text}\n\n{section}\n", encoding="utf-8")
    print(f"보고서: {path} · 내 실험 절 붙임")
    print(section.replace("\n\n", "\n"))  # 빈 줄 없이 보여 준다
    blank = [k for k in MY_TRY_HINT if WRITE.format(MY_TRY_HINT[k])
             in section]
    if blank:
        print(f"빈칸 {len(blank)}개({'·'.join(blank)}): MY_TRY에 직접 "
              "쓰고 다시 실행하세요")
    return path


# 구글(제미나이) API 키 모양만 본다. 다른 서비스 키는 못 잡는다
KEY_LIKE = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
DATA_FILES = (".csv", ".wav", ".flac", ".mp3", ".mp4", ".npz", ".npy",
              ".pkl", ".pt", ".safetensors", ".zip", ".parquet")
IMAGE_FILES = (".jpg", ".jpeg", ".png")  # 내가 그린 그래프일 수도 있음
SAVED_FILES = (".jsonl", ".json")  # 모델 응답을 저장한 형식
BIG = 10 * 1024 * 1024  # 10MB
SKIP = {".git", "__pycache__", ".ipynb_checkpoints"}


def file_warnings(path, root):
    """파일 하나의 공개 전 경고 목록"""
    found, suffix = [], path.suffix.lower()
    if path.name == ".env" or path.name.startswith(".env."):
        found.append(("비밀값 파일", ".env 파일은 올리지 않음"))
    if path.stat().st_size > BIG:
        found.append(("10MB 넘음", "받는 코드만 두기"))
    if suffix in DATA_FILES:
        found.append(("데이터 파일", "원 데이터면 빼고 받는 코드만"))
    if suffix in IMAGE_FILES:
        found.append(("그림 파일", "원 데이터 그림이면 빼기"))
    if suffix in SAVED_FILES and path.name != "verdicts.jsonl":
        found.append(("저장 응답", "고객사 데이터를 보냈다면 빼기"))
    if path.stat().st_size <= BIG:
        body = path.read_text(encoding="utf-8", errors="ignore")
        if KEY_LIKE.search(body):
            found.append(("API 키 모양", "키를 지우고 키를 새로 만들기"))
    name = str(path.relative_to(root))
    return [(name, kind, todo) for kind, todo in found]


def precheck_repo(path):
    """공개 전 점검: 고치지 않고 경고만 표로 돌려준다"""
    root = Path(path)
    lines = []
    for file in sorted(root.rglob("*")):
        if file.is_file() and not SKIP & set(file.parts):
            lines += file_warnings(file, root)
    for need in ("README.md", "LICENSE"):
        if not (root / need).exists():
            lines.append((need, "없음", "저장소 맨 위에 두기"))
    return pd.DataFrame(lines, columns=["파일", "점검", "할 일"])
