"""3장 1부 비교표·판정 기록

판정 규칙: 무거운 방법(딥러닝·LLM)의 1,000건당 가정 비용이
전통 ML 대표와 흔들림 안에서 다르면 '흔들림 안'(필요 없음), 범위를
넘어 낮으면 '범위를 넘어 낮음'(필요), 넘어 높으면 '범위를 넘어 높음'.
- 전체 테스트로 잰 방법: 두 반복 범위가 겹치는가(against)
- 표본으로만 잰 방법(LLM 등): 같은 표본으로 다시 채점한 전통 ML 값이
  그 방법의 반복 범위 안인가(within)가 주 규칙, 전체 범위 겹침은
  보조로 함께 적는다(day5 판정 규칙 구현, 4~10장도 같음)
4장부터: 지표가 클수록 좋으면(결함 8종 평균 재현율) higher_is_better=True.
범위 규칙은 같고 '범위를 넘어 높음'이 '필요' 쪽이 된다(is_win)
6장부터(3부): 주 지표는 다시 1,000건당 가정 비용. 판정은 형태소 단위가
띄어쓰기 단위를 이기는가(judge 그대로), 아슬아슬 문턱에 표본 한 건 값을
더할 수 있다(close_limit). 3~5장 호출은 그대로 같은 결과
7장부터: 표본으로만 잰 방법은 같은 표본에서 기준선과 짝지은
부트스트랩을 반드시 하고(row['bootstrap']), 95% 구간이 0을 품으면
같은 표본 규칙이 범위를 넘었어도 '흔들림 안'(boot_result). 전체
테스트로 잰 방법은 그대로(아슬아슬할 때만 보조)
"""
import datetime
import json
from importlib import metadata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .report import show

COST_1000 = "1,000건당 가정 비용(원)"
RANGE = "흔들림 범위(원)"
COLUMNS = ["방법", COST_1000, RANGE, "PR-AUC", "재현율",
           "학습·예측 시간", "비용", "설명 가능성", "전통 ML과 비교"]
VERDICT_FILE = "verdicts.jsonl"
HEAVY = ("딥러닝", "LLM")


def seconds_text(seconds):
    """초를 표 칸 글자로: 0.4초, 12초, 9분 50초"""
    if seconds < 10:
        return f"{seconds:.1f}초"
    if seconds < 60:
        return f"{seconds:.0f}초"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}분 {rest}초"


def against(row, base):
    """한 행의 범위를 전통 ML 범위와 견준다"""
    if row["low"] > base["high"]:
        return "범위를 넘어 높음"
    if row["high"] < base["low"]:
        return "범위를 넘어 낮음"
    return "흔들림 안"


def within(value, row):
    """비교 방법 값 하나가 이 방법의 반복 범위 안인가"""
    if value > row["high"]:
        return "범위를 넘어 낮음"  # 이 방법 범위 전체가 비교 값보다 낮다
    if value < row["low"]:
        return "범위를 넘어 높음"
    return "흔들림 안"


def overlap(row, base):
    """두 범위가 겹친 폭(원). 음수면 그만큼 떨어져 있다"""
    return (min(row["high"], base["high"])
            - max(row["low"], base["low"]))


def number(value, unit):
    """판정 기록에 남길 숫자: 원이면 정수, 아니면 소수 넷째 자리"""
    return int(value) if unit == "원" else round(float(value), 4)


def judge(row, base, higher_is_better=False, unit="원"):
    """무거운 방법 한 행의 판정과 근거

    row에 base_same(같은 표본으로 다시 채점한 전통 ML 1,000건당 값)이
    있으면 표본 규칙(within)이 판정, 없으면 범위 겹침(against)이 판정.
    higher_is_better·unit은 4장부터(3장 기록에는 칸을 더하지 않는다).
    7장부터 표본 규칙 행에 bootstrap(bootstrap_diff 결과)이 있으면
    boot_result로 판정을 한 번 더 거른다
    """
    check = {
        "method": row["name"], "kind": row["kind"],
        "short": row.get("short", row["name"]),
        "low": number(row["low"], unit),
        "high": number(row["high"], unit),
        "overlap": number(overlap(row, base), unit),
        "overlap_result": against(row, base),
    }
    if higher_is_better:
        check["higher_is_better"] = True
    if unit != "원":
        check["unit"] = unit
    same = row.get("base_same")
    if same is None:
        check.update(rule="전체 범위 겹침",
                     result=check["overlap_result"])
    else:
        check.update(rule="같은 표본 비교", same_n=row["same_n"],
                     runs=row.get("runs"), base_same=number(same, unit),
                     result=within(same, row))
        if "count_word" in row:  # 5장부터: 표본 세는 말(기본 '건')
            check["count_word"] = row["count_word"]
        boot = row.get("bootstrap")
        if boot is not None:  # 7장부터
            check.update(within_result=check["result"], bootstrap=boot,
                         result=boot_result(check["result"], boot))
    return check


def boot_result(result, boot):
    """짝지은 부트스트랩 95% 구간이 0을 품으면 '흔들림 안'

    같은 표본 규칙(within)이 범위를 넘었다고 해도, 같은 표본을 다시
    뽑은 차이가 반대쪽으로도 나오면 이겼다(졌다)고 하지 않는다
    """
    if boot["low"] <= 0 <= boot["high"]:
        return "흔들림 안"
    return result


def boot_text(boot):
    """부트스트랩 근거 한 구절: 95% 구간 -65,000~+34,000원(0을 품음)"""
    side = "0을 품음" if boot["low"] <= 0 <= boot["high"] else "0 밖"
    return (f"95% 구간 {boot['low']:+,}~{boot['high']:+,}원"
            f"({side})")


def is_win(check):
    """범위를 넘어 '더 좋은' 쪽인가(지표 방향에 따라 높음/낮음)"""
    better = ("범위를 넘어 높음" if check.get("higher_is_better")
              else "범위를 넘어 낮음")
    return check["result"] == better


def close_limit(width, share=0.1, step=None):
    """아슬아슬 문턱: 범위 폭 × share, step을 주면 2 × step과 큰 쪽

    6장부터: step은 표본 한 건이 지표를 움직이는 값
    (one_sample_step). 같은 표본 비교는 두 방법의 예측이 한 건씩만
    갈려도 차이가 그만큼 움직여 2배로 둔다. step=None이면 5장까지와 같다
    """
    limit = share * width
    return limit if step is None else max(limit, 2 * step)


def is_close(check, base, share=0.1, step=None):
    """아슬아슬한가: 겹친 폭(또는 간격)이 문턱(close_limit) 안쪽

    이때만 짝지은 부트스트랩 구간을 보조로 덧붙인다.
    5장부터: 같은 표본 비교(LLM)는 같은 표본 전통 ML 값과 그 방법 반복
    범위의 가까운 끝 사이가 그 범위 폭의 share 안쪽이면 아슬아슬.
    6장부터: step을 주면 문턱이 max(폭 × share, 2 × step)
    """
    if check.get("rule") == "같은 표본 비교":
        width = check["high"] - check["low"]
        gap = min(abs(check["base_same"] - check["low"]),
                  abs(check["base_same"] - check["high"]))
        return gap <= close_limit(width, share, step)
    width = base["high"] - base["low"]
    return abs(check["overlap"]) <= close_limit(width, share, step)


def one_sample_step(y, unit="원", worst=None):
    """표본 한 건이 지표를 움직이는 값

    unit이 '원'이면 한 건의 가장 큰 가정 비용(worst) × 1,000 / 표본 수
    (1,000건당 값이 한 건 때문에 움직이는 최댓값), 그 밖(재현율)이면
    1 / 양성 수(정답이 0이 아닌 수)
    """
    if unit == "원":
        return worst * 1000 / len(y)
    return 1 / int(np.count_nonzero(y))


def bootstrap_diff(cost_a, cost_b, n=5000, seed=42):
    """같은 표본의 방문별 가정 비용 두 벌로 잰 1,000건당 차이(a-b)

    방문(행)을 n번 다시 뽑아(짝지은 부트스트랩) 차이의 95% 구간과
    a가 더 싼 비율을 돌려준다. 판정(judge)에는 쓰지 않는 보조 근거
    """
    a = np.asarray(cost_a, dtype=float)
    b = np.asarray(cost_b, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (a - b)[picks].mean(axis=1) * 1000
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": int(round(low)), "high": int(round(high)),
            "a_cheaper": round(float(np.mean(diffs < 0)), 3),
            "n": n, "seed": seed}


def bootstrap_recall(y, pred_a, pred_b, n=2000, seed=42, classes=9):
    """같은 테스트 맵의 예측 두 벌로 잰 결함 8종 평균 재현율 차이(a-b)

    맵을 n번 다시 뽑아(짝지은 부트스트랩) 차이의 95% 구간과 a가 더
    높은 비율. 판정(judge)에는 쓰지 않는 보조 근거
    """
    y = np.asarray(y)
    hits = [np.asarray(p) == y for p in (pred_a, pred_b)]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        rows = rng.integers(0, len(y), len(y))
        total = np.bincount(y[rows], minlength=classes)[1:]
        means = [np.bincount(y[rows], weights=hit[rows],
                             minlength=classes)[1:] / np.maximum(total, 1)
                 for hit in hits]
        diffs[i] = means[0].mean() - means[1].mean()
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": round(float(low), 4), "high": round(float(high), 4),
            "a_higher": round(float(np.mean(diffs > 0)), 3),
            "n": n, "seed": seed}


def verdict_checks(rows, higher_is_better=False, unit="원"):
    """무거운 방법마다 judge 결과(비교표와 판정 기록이 같이 쓴다)

    범위를 재지 않은 무거운 행(4장 LLM '5장에서' 등)은 건너뛴다
    """
    base = next(r for r in rows if r["kind"] == "전통 ML")
    return [judge(row, base, higher_is_better, unit) for row in rows
            if row["kind"] in HEAVY and row.get("low") is not None]


def topic(word):
    """word 뒤에 붙을 '은/는'. 한글은 받침으로, 그 밖(CNN 등)은 '은'"""
    last = word[-1]
    if "가" <= last <= "힣":
        return "은" if (ord(last) - ord("가")) % 28 else "는"
    return "은"


def value_text(value, unit="원"):
    """판정 문장의 숫자: 2,150,000원 / 0.712"""
    return f"{value:,}원" if unit == "원" else f"{value:.3f}"


def rough_won(value):
    """면접 답변의 어림 금액. 1만 원 넘으면 5천 원 단위(25,213 →
    '2만 5천 원'). 반올림으로 크게 부풀리지 않게"""
    if value < 10_000:
        return f"{round(value, -3):,.0f}원"
    man, rest = divmod(round(value / 5_000) * 5_000, 10_000)
    return f"{man}만" + (f" {rest // 1_000}천" if rest else "") + " 원"


def overlap_text(check):
    """범위 겹침 근거. 원 단위가 아니면 숫자 뒤에 조사가 오지 않게 쓴다"""
    gap, unit = check["overlap"], check.get("unit", "원")
    if unit != "원":
        if gap < 0:
            return f"전체 범위 사이가 {-gap:.3f}만큼 떨어짐"
        return f"전체 범위가 {gap:.3f}만큼 겹침"
    if gap < 0:
        return f"전체 범위 사이 간격 {-gap:,}원"
    return f"전체 범위 겹침 {gap:,}원"


def reason_text(check, base_name="전통 ML"):
    """판정 근거 한 구절. 끝이 늘 '원'·'안'·'밖'이라 '이라'를 붙인다"""
    if check["rule"] == "전체 범위 겹침":
        return overlap_text(check)
    runs = f"{check['runs']}회" if check.get("runs") else "반복"
    within = check.get("within_result", check["result"])
    where = "안" if within == "흔들림 안" else "밖"
    unit = check.get("unit", "원")
    low, high = (value_text(check[k], unit) for k in ("low", "high"))
    count = check.get("count_word", "건")
    return (f"같은 {check['same_n']}{count} {base_name} "
            f"{value_text(check['base_same'], unit)}이 {runs} 범위"
            f"({low.removesuffix('원')}~{high}) {where}")


def show_checks(checks, base_name="전통 ML"):
    """비교표 아래: 방법마다 판정 근거(주 규칙 → 판정, 보조)"""
    print("판정 근거:")
    for check in checks:
        print(f"- {check['method']}: {reason_text(check, base_name)}"
              f" → {check['result']}")
        if check["rule"] != "전체 범위 겹침":
            print(f"  보조: {overlap_text(check)}"
                  f"({check['overlap_result']})")


def range_text(row):
    """흔들림 범위 칸. 범위를 재지 않은 방법(기준선)은 '-'"""
    if row.get("low") is None:
        return "-"
    return f"{row['low']:,}~{row['high']:,}"


def compare_table(rows, show_table=True):
    """1부 비교표. rows는 방법마다 dict 하나

    칸: name·kind(기준선/전통 ML/딥러닝/LLM)·cost_1000·low·high·
    pr_auc·recall·time·cost·explain. 범위를 재지 않았으면 low=None.
    표본으로만 잰 방법은 base_same·same_n·runs도 준다(judge)
    """
    results = {c["method"]: c["result"] for c in verdict_checks(rows)}
    table = pd.DataFrame([{
        "방법": row["name"],
        COST_1000: row["cost_1000"],
        RANGE: range_text(row),
        "PR-AUC": round(row["pr_auc"], 3),
        "재현율": round(row["recall"], 3),
        "학습·예측 시간": row["time"],
        "비용": row["cost"],
        "설명 가능성": row["explain"],
        "전통 ML과 비교": results.get(row["name"], "-"),
    } for row in rows], columns=COLUMNS)
    if show_table:
        show_compare(table)
    return table


def show_compare(table):
    show(table, formatters={COST_1000: "{:,}".format})


def range_numbers(text, cost):
    """'5,100~5,600' → (5100, 5600). '-'면 (cost, cost)"""
    if text == "-":
        return cost, cost
    low, high = text.split("~")
    return int(low.replace(",", "")), int(high.replace(",", ""))


def range_bars(ax, rows):
    """범위를 잰 행에만 흔들림 범위(검은 선)를 그린다(기준선은 없음)"""
    ranged = rows[rows[RANGE] != "-"]
    won = ranged[COST_1000]
    spans = [range_numbers(text, cost)
             for text, cost in zip(ranged[RANGE], won)]
    left = [(cost - low) / 10_000 for cost, (low, _) in zip(won, spans)]
    right = [(high - cost) / 10_000 for cost, (_, high) in zip(won, spans)]
    ax.errorbar(won / 10_000, ranged["방법"], xerr=[left, right],
                fmt="none", ecolor="black", capsize=4)


def compare_plot(table):
    """1,000건당 가정 비용 막대 + 흔들림 범위(검은 선)"""
    rows = table[::-1]
    won = rows[COST_1000]
    costs = won / 10_000
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(rows["방법"], costs, color="#b9a8f7")
    range_bars(ax, rows)
    for y, (cost, label) in enumerate(zip(won, rows["학습·예측 시간"])):
        text = f"{cost:,}원" + ("" if label == "-" else f" · {label}")
        ax.text(costs.max() * 1.02, y, text, va="center", fontsize=9)
    ax.set_xlabel("방문 1,000건당 가정 비용(만 원, 낮을수록 좋음)")
    ax.set_xlim(0, costs.max() * 1.9)
    ax.set_title("1부 비교: 구매 예측(테스트 세트, 검은 선은 흔들림 범위)",
                 fontsize=11)
    fig.tight_layout()
    plt.show()


def compare_path(name):
    return config.SAVED_DIR / f"{name}.csv"


def save_compare(table, name="ch03-compare"):
    """1부 비교표를 CSV로 저장한다(짧은 길이 읽는다)"""
    path = compare_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print("저장:", path)
    return path


def save_preds(table, name):
    """예측 표를 csv.gz로 저장한다. 시각을 0으로 적어 내용이 같으면
    파일도 같다(저장소에서 실행마다 바뀌지 않게)"""
    path = config.SAVED_DIR / f"{name}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False,
                 compression={"method": "gzip", "mtime": 0})
    print("저장:", path)
    return path


def load_compare(name="ch03-compare"):
    """저장한 1부 비교표를 읽어 출력한다"""
    table = pd.read_csv(compare_path(name))
    show_compare(table)
    return table


def package_versions(names=("scikit-learn", "torch", "google-genai",
                            "shap")):
    """판정 기록에 남길 패키지 버전"""
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


VERDICT_HEADS = ("본 차이", "고른 방법", "다시 볼 조건")


def verdict_lines(seen, pick, revisit):
    """장 끝 판정 세 마디를 한 줄씩: 본 차이 / 고른 방법 / 다시 볼 조건

    결과 말(규칙 표기)은 근거로 괄호에만 두고, 사람이 읽을 문장은
    무엇을 보고 무엇을 골랐는지, 언제 다시 볼지로 쓴다
    """
    return "\n".join(f"{head}: {text}" for head, text
                     in zip(VERDICT_HEADS, (seen, pick, revisit)))


def record_verdict(part, chapter, table, verdict, interview, models,
                   task="", data="", checks=None, path=None, stage=None,
                   assumptions=None, packages=None, scenarios=None,
                   revisit=None, caveat=None):
    """판정 기록(saved/verdicts.jsonl)에 이 장의 줄을 쓴다

    같은 부·장의 줄이 이미 있으면 바꿔 쓴다(다시 실행해도 한 줄).
    checks는 verdict_checks 결과(방법마다 규칙·판정·보조 근거).
    4장부터 stage("중간"/"최종")·assumptions(가정값)·packages(버전을
    남길 패키지 이름)를 줄 수 있다. 주지 않으면 3장과 같은 칸만 쓴다.
    5장부터 scenarios(상황 갈래마다 {scenario, verdict, checks})를
    줄 수 있다(2부 최종 판정의 '8종 분류'·'새 불량' 두 갈래).
    revisit(다시 볼 조건 한 줄)·caveat(규칙 표기를 그대로 읽으면
    안 되는 이유 한 줄, 없으면 None)은 줄 때만 기록한다.
    4~11장이 같은 형식으로 한 줄씩 더하고 12장이 읽는다
    """
    path = path or config.SAVED_DIR / VERDICT_FILE
    versions = (package_versions(packages) if packages
                else package_versions())
    record = {
        "part": part, "chapter": chapter, "task": task,
        "table": table.to_dict(orient="records"),
        "checks": checks or [],
        "verdict": verdict, "interview": interview,
        "date": datetime.date.today().isoformat(),
        "models": models, "versions": versions, "data": data,
    }
    if stage is not None:
        record["stage"] = stage
    if assumptions is not None:
        record["assumptions"] = assumptions
    if scenarios is not None:
        record["scenarios"] = scenarios
    if revisit is not None:  # 판정 세 마디의 셋째 줄과 주의 한 줄
        record["revisit"] = revisit
        record["caveat"] = caveat
    lines = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            old = json.loads(line)
            if (old["part"], old["chapter"]) != (part, chapter):
                lines.append(line)
    lines.append(json.dumps(record, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"판정 기록: {path.name} {len(lines)}줄째({part}부 {chapter}장)")
    return record


def read_verdicts(path=None):
    """판정 기록을 표로 읽는다(앞 판정을 받는 장과 12장이 쓴다)"""
    path = path or config.SAVED_DIR / VERDICT_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line])


# 4장부터(2부): 주 지표가 결함 8종 평균 재현율(클수록 좋음)
RECALL = "결함 8종 평균 재현율"
SPAN = "흔들림 범위"
RECALL_COLUMNS = ["방법", RECALL, SPAN, "정상→불량 비율", "정확도",
                  "학습·예측 시간", "비용", "설명 가능성", "전통 ML과 비교"]


def ratio_text(value, digits=3):
    """표 칸 숫자. 재지 않은 칸(None)은 '-'"""
    return "-" if value is None else f"{value:.{digits}f}"


def recall_table(rows, show_table=True, later="5장에서"):
    """2부 비교표. rows는 방법마다 dict 하나

    칸: name·kind·recall·low·high·false_alarm·accuracy·time·cost·
    explain. 범위를 재지 않았으면 low=None. 아직 재지 않은 방법
    (4장의 LLM)은 recall=None이면 칸마다 later를 적는다
    """
    checks = verdict_checks(rows, higher_is_better=True, unit="")
    results = {c["method"]: c["result"] for c in checks}
    lines = []
    for row in rows:
        if row.get("recall") is None:
            lines.append([row["name"]] + [later] * 8)
            continue
        span = ("-" if row.get("low") is None
                else f"{row['low']:.3f}~{row['high']:.3f}")
        lines.append([
            row["name"], ratio_text(row["recall"]), span,
            ratio_text(row["false_alarm"]), ratio_text(row["accuracy"]),
            row["time"], row["cost"], row["explain"],
            results.get(row["name"], "-")])
    table = pd.DataFrame(lines, columns=RECALL_COLUMNS)
    if show_table:
        show(table)
    return table


def span_numbers(text):
    """'0.815~0.833' → (0.815, 0.833). '-'면 (None, None)"""
    if text == "-":
        return None, None
    low, high = text.split("~")
    return float(low), float(high)


def kind_of(name):
    """비교표 방법 이름의 앞말로 종류를 정한다"""
    for kind in ("기준선", "전통 ML", "딥러닝", "LLM"):
        if name.startswith(kind):
            return kind
    return name


def rows_from_record(record):
    """판정 기록 한 줄의 표를 비교표 rows로 되돌린다

    5장이 4장 2부 중간 표(verdicts.jsonl 2줄째)를 이어 쓸 때 쓴다.
    아직 재지 않은 줄(칸이 '5장에서')은 recall=None. 숫자는 표에
    적힌 소수 셋째 자리 값이다(판정 근거는 기록의 checks를 쓴다)
    """
    shorts = {c["method"]: c["short"] for c in record.get("checks", [])}
    rows = []
    for line in record["table"]:
        name = line["방법"]
        if line[RECALL] == "5장에서":
            rows.append({"name": name, "kind": kind_of(name),
                         "low": None, "recall": None})
            continue
        low, high = span_numbers(line[SPAN])
        rows.append({
            "name": name, "kind": kind_of(name),
            "short": shorts.get(name, name), "low": low, "high": high,
            "recall": float(line[RECALL]),
            "false_alarm": float(line["정상→불량 비율"]),
            "accuracy": float(line["정확도"]),
            "time": line["학습·예측 시간"], "cost": line["비용"],
            "explain": line["설명 가능성"]})
    return rows


# 6장부터(3부): 주 지표는 1부처럼 1,000건당 가정 비용(작을수록 좋음)
STAGE_COLUMNS = ["방법", COST_1000, RANGE, "재현율 / 정밀도",
                 "학습·예측 시간", "설명 가능성", "앞 단계와 비교"]


def stage_table(rows, show_table=True, later="7장에서"):
    """3부 비교표. rows는 방법마다 dict 하나(위에서 아래로 단계 순서)

    칸: name·cost_1000·low·high·recall·precision·time·explain.
    범위를 재지 않았으면 low=None. 아직 재지 않은 방법(6장의 딥러닝·
    LLM)은 cost_1000=None이면 칸마다 later. '앞 단계와 비교'는 범위를
    잰 바로 앞 줄과 범위 겹침(against)으로 견준다(판정은 따로 judge)
    """
    lines, before = [], None
    for row in rows:
        if row.get("cost_1000") is None:
            lines.append([row["name"]] + [later] * 6)
            continue
        ranged = row.get("low") is not None
        step = "-"
        if ranged and before is not None:
            step = against(row, before)
        lines.append([
            row["name"], f"{row['cost_1000']:,}", range_text(row),
            f"{row['recall']:.3f} / {row['precision']:.3f}",
            row["time"], row["explain"], step])
        if ranged:
            before = row
    table = pd.DataFrame(lines, columns=STAGE_COLUMNS)
    if show_table:
        show(table)
    return table


def stage_plot(table, title, skip=None):
    """1,000건당 가정 비용 막대 + 흔들림 범위(검은 선)

    잰 줄만 그린다. skip(방법 이름)은 너무 커서 막대에서 빼고, 뺀 줄의
    이름·값은 제목 아래 한 줄로 적는다(표에는 그대로 있음)
    """
    rows = table[table[RANGE] != "7장에서"]
    note = ""
    if skip is not None:
        left = rows[rows["방법"] == skip]
        if len(left):
            note = (f"\n({skip} {left[COST_1000].iloc[0]}원은 "
                    "막대에서 뺌)")
        rows = rows[rows["방법"] != skip]
    rows = rows[::-1]
    won = rows[COST_1000].str.replace(",", "").astype(int) / 10_000
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.6))
    places = range(len(rows))
    ax.barh(places, won, color="#b9a8f7")
    for y, text in zip(places, rows[RANGE]):
        if text != "-":  # 범위가 막대 끝을 품지 않을 수도 있다
            low, high = (v / 10_000 for v in range_numbers(text, 0))
            ax.plot([low, high], [y, y], color="black", linewidth=1.2)
            ax.plot([low, high], [y, y], "|", color="black",
                    markersize=10)
    for y, (value, text) in enumerate(zip(rows[COST_1000], rows[RANGE])):
        span = "" if text == "-" else f" ({text})"
        ax.text(won.max() * 1.03, y, f"{value}원{span}", va="center",
                fontsize=9)
    ax.set_yticks(list(places), rows["방법"], fontsize=9)
    ax.set_xlim(0, won.max() * 1.75)
    ax.set_xlabel("리뷰 1,000건당 가정 비용(만 원, 낮을수록 좋음, "
                  "검은 선은 흔들림 범위)")
    ax.set_title(title + note, fontsize=11)
    fig.tight_layout()
    plt.show()


# 7장부터(3부 최종): 6장 표를 이어 받아 무거운 방법 두 줄을 채운다
FINAL_COLUMNS = ["방법", COST_1000, RANGE, "재현율 / 정밀도",
                 "시간(학습 / 1,000건 예측)", "API 요금(1,000건당)", "판정"]


def stage_rows(record):
    """판정 기록 한 줄(6장 3부 중간 표)을 비교표 rows로 되돌린다

    아직 재지 않은 줄(칸이 '7장에서')은 뺀다. 숫자는 표에 적힌 값이다
    """
    rows = []
    for line in record["table"]:
        cost = line[COST_1000].replace(",", "")
        if not cost.isdigit():  # '7장에서'
            continue
        cost = int(cost)
        low, high = range_numbers(line[RANGE], None)
        recall, precision = (float(value) for value in
                             line["재현율 / 정밀도"].split(" / "))
        kind = "기준선" if line["방법"].startswith("기준선") else "전통 ML"
        rows.append({"name": line["방법"], "kind": kind,
                     "cost_1000": cost, "low": low, "high": high,
                     "recall": recall, "precision": precision,
                     "time": line["학습·예측 시간"]})
    return rows


def final_table(rows, show_table=True):
    """3부 최종 비교표(7열). rows는 방법마다 dict 하나

    칸: name·cost_1000·low·high·recall·precision·time·fee·verdict.
    범위를 재지 않았으면 low=None, 재현율을 재지 않았으면 recall=None
    """
    lines = []
    for row in rows:
        found = "-"
        if row.get("recall") is not None:
            found = f"{row['recall']:.3f} / {row['precision']:.3f}"
        lines.append([row["name"], f"{row['cost_1000']:,}",
                      range_text(row), found, row.get("time", "-"),
                      row.get("fee", "-"), row.get("verdict", "-")])
    table = pd.DataFrame(lines, columns=FINAL_COLUMNS)
    if show_table:
        show(table)
    return table


# 8장부터(4부): 답이 셋(맞힘·넘김·잘못 처리). 주 지표는 1,000건당 가정
# 비용(맞힘 0원, 넘김 500원, 잘못 5,000원)
FRONT_COLUMNS = ["방법", COST_1000, RANGE, "넘김 / 잘못 알아들음",
                 "시간(학습 / 1건 응답)", "API 요금(1,000건당)", "판정"]


def front_table(rows, show_table=True):
    """4부 비교표(7열). rows는 방법마다 dict 하나

    칸: name·cost_1000·low·high·handover·wrong(비율)·time·fee·verdict.
    범위를 재지 않았으면 low=None, 비율을 재지 않았으면 handover=None
    """
    lines = []
    for row in rows:
        rates = "-"
        if row.get("handover") is not None:
            rates = f"{row['handover']:.1%} / {row['wrong']:.1%}"
        lines.append([row["name"], f"{row['cost_1000']:,}",
                      range_text(row), rates, row.get("time", "-"),
                      row.get("fee", "-"), row.get("verdict", "-")])
    table = pd.DataFrame(lines, columns=FRONT_COLUMNS)
    if show_table:
        show(table)
    return table


def front_plot(table, title, skip=None, side=None, side_title=""):
    """4부 비교 막대(1,000건당 가정 비용, 검은 선은 흔들림 범위)

    skip(방법 이름)은 너무 커서 막대에서 빼고 제목 아래 한 줄로 적는다.
    side({이름: 원})를 주면 오른쪽 칸에 막대를 더 그린다(화자 누수)
    """
    rows = table
    if skip is not None:
        left = rows[rows["방법"] == skip]
        if len(left):
            title += f"\n({skip} {left[COST_1000].iloc[0]}원은 막대에서 뺌)"
        rows = rows[rows["방법"] != skip]
    rows = rows[::-1]
    won = rows[COST_1000].str.replace(",", "").astype(int) / 10_000
    wide = (1, 0.45) if side else (1,)
    fig, axes = plt.subplots(1, len(wide), figsize=(11 if side else 8,
                             0.55 * len(rows) + 1.6),
                             gridspec_kw={"width_ratios": wide})
    ax = axes[0] if side else axes
    places = range(len(rows))
    ax.barh(places, won, color="#b9a8f7")
    for y, (value, text) in enumerate(zip(rows[COST_1000], rows[RANGE])):
        if text != "-":
            low, high = (v / 10_000 for v in range_numbers(text, 0))
            ax.plot([low, high], [y, y], color="black", linewidth=1.2)
            ax.plot([low, high], [y, y], "|", color="black",
                    markersize=10)
        ax.text(won.max() * 1.03, y, f"{value}원", va="center",
                fontsize=9)
    ax.set_yticks(list(places), rows["방법"], fontsize=9)
    ax.set_xlim(0, won.max() * 1.35)
    ax.set_xlabel("ARS 대답 1,000건당 가정 비용(만 원, 낮을수록 좋음)")
    ax.set_title(title, fontsize=11)
    if side:
        names = list(side)[::-1]
        values = [side[n] / 10_000 for n in names]
        axes[1].barh(range(len(names)), values, color="#d9d2f7")
        for y, value in enumerate(values):
            axes[1].text(value * 1.03, y, f"{value * 10_000:,.0f}원",
                         va="center", fontsize=9)
        axes[1].set_yticks(range(len(names)), names, fontsize=9)
        axes[1].set_xlim(0, max(values) * 1.6)
        axes[1].set_xlabel("1,000건당 가정 비용(만 원)")
        axes[1].set_title(side_title, fontsize=11)
    fig.tight_layout()
    plt.show()
