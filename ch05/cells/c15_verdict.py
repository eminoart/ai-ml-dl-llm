from review_kit import (GEMINI_MODEL, bootstrap_recall, is_close,
                        is_win, record_verdict)
from review_kit.compare import topic, verdict_lines


def mixed(check, row, base):
    """규칙 표기는 갈렸는데 손 특징 테스트 값이 그 방법 범위 안인가"""
    if check["rule"] == "같은 표본 비교":  # 같은 200장 값과 견줌
        return False
    inside = row["low"] <= base["recall"] <= row["high"]
    return inside and check["result"] != "흔들림 안"


def recall_said(check, row, base):
    """방법 하나의 재현율 차이를 쉬운 말로(규칙 표기는 괄호에만)"""
    name = check["short"] + topic(check["short"])
    more = "높습니다" if is_win(check) else "낮습니다"
    if check["rule"] == "같은 표본 비교":  # 표 값과 같게 row로 쓴다
        runs = f"{check['runs']}회({row['low']:.3f}~{row['high']:.3f})"
        same = (f"같은 {check['same_n']}장 손 특징"
                f"({row['base_same']:.3f})")
        if check["result"] == "흔들림 안":
            return (f"{name} {runs} {same}과 재현율 차이를 가를 수 "
                    "없습니다(규칙 표기 '흔들림 안').")
        return f"{name} {runs} 모두 {same}보다 재현율이 {more}."
    if mixed(check, row, base):
        return (f"{name} 범위끼리는 {abs(check['overlap']):.3f} "
                f"떨어졌지만(규칙 표기 '{check['result']}') 손 특징 "
                f"테스트 값이 그 범위({row['low']:.3f}~"
                f"{row['high']:.3f}) 안이라 재현율 차이를 가를 수 "
                "없습니다.")
    if check["result"] == "흔들림 안":
        return (f"{name} 손 특징과 재현율 차이를 가를 수 없습니다"
                "(규칙 표기 '흔들림 안').")
    return f"{name} 재현율이 손 특징 범위를 넘어 {more}."


def eight_parts(checks, rows, hand_name):
    """① 학습 데이터가 있는 8종 분류: 세 마디와 주의 한 줄"""
    base, cnn = rows[1], rows[2]  # 손 특징 줄, 작은 CNN 줄
    pairs = list(zip(checks, rows[2:]))
    scores = ", ".join(f"{c['short']} {r['recall']:.3f}"
                       for c, r in pairs)
    seen = (f"결함 8종 평균 재현율은 손 특징 {base['recall']:.3f}, "
            f"{scores}입니다. "
            + " ".join(recall_said(c, r, base) for c, r in pairs))
    won = [c["short"] for c in checks if is_win(c)]
    pick = (f"{'·'.join(won)}입니다." if won else
            f"손 특징 + {hand_name}입니다. 딥러닝·LLM은 쓰지 않습니다.")
    revisit = ("정상 재검이 비싼 현장이면 다시 봅니다. 정상을 불량으로 "
               f"올리는 비율은 작은 CNN {cnn['false_alarm']:.3f}, 손 특징 "
               f"{base['false_alarm']:.3f}입니다.")
    caveat = None
    if mixed(checks[0], cnn, base):  # checks[0]은 작은 CNN
        caveat = (f"작은 CNN '{checks[0]['result']}'은 범위끼리 견준 "
                  f"표기입니다. 손 특징 테스트 값({base['recall']:.3f})"
                  f"이 CNN 범위({cnn['low']:.3f}~{cnn['high']:.3f}) "
                  "안이라 '손 특징이 낫다'로 읽지 않습니다(4장).")
    return (seen, pick, revisit), caveat


def new_parts(c, catch, new_defect):
    """② 학습 데이터가 없는 새 불량: 세 마디"""
    seen = (f"{new_defect} {c['same_n']}장 재현율은 LLM {c['runs']}회 "
            f"{c['low']:.3f}~{c['high']:.3f}, 같은 예시 {c['shots']}장"
            f"으로 배운 손 특징 {c['base_same']:.3f}입니다.")
    seen += (f" 예시 {catch}장을 모으면 손 특징이 LLM 범위에 닿습니다."
             if catch is not None else " 예시 20장을 모아도 손 특징이 "
             "LLM 범위에 닿지 않았습니다.")
    near = f"{(c['low'] + c['high']) / 2:.1f}"  # 3회 범위 가운데
    if is_win(c):
        pick = (f"LLM을 첫 분류 후보로 쓰고, 재현율이 {near} 안팎이라 "
                "사람이 다시 봅니다.")
    else:
        pick = "LLM은 쓰지 않고 예시 몇 장으로 손 특징을 다시 배웁니다."
    revisit = (f"예시가 {catch}장쯤 모이면 손 특징 모델로 바꿉니다."
               if catch is not None else
               "예시가 더 모이면 손 특징을 다시 배워 견줍니다.")
    return seen, pick, revisit


# 판정 규칙: 흔들림 범위를 넘어 이겨야 '필요'. 두 갈래로 낸다
# ① 학습 데이터가 있는 8종 분류(c14의 checks)
(seen_8, pick_8, revisit_8), caveat = eight_parts(checks, rows,
                                                  hand_name)
checks[0].pop("caveat", None)  # 4장 기록에서 온 주의는 새로 단다
if caveat:  # 12장 지도가 이 칸에 '*'를 붙인다
    checks[0]["caveat"] = caveat
# ② 학습 데이터가 없는 새 불량(c10의 new_check, catch)
c = new_check
seen_new, pick_new, revisit_new = new_parts(c, catch, NEW_DEFECT)
verdict_8 = verdict_lines(seen_8, pick_8, revisit_8)
verdict_new = verdict_lines(seen_new, pick_new, revisit_new)
revisit = f"8종 분류: {revisit_8} 새 불량: {revisit_new}"
verdict = verdict_lines(f"8종 분류: {seen_8} 새 불량: {seen_new}",
                        f"8종 분류: {pick_8} 새 불량: {pick_new}",
                        revisit)
near = f"{(c['low'] + c['high']) / 2:.1f}"  # 면접 답변에도 쓴다
base = rows[1]  # 전통 ML(손 특징) 줄
# 면접 답변: 숫자는 둥근 값 두 개까지
llm_8 = next(c for c in checks if c["kind"] == "LLM")
interview = ("사람이 보는 기준을 숫자로 만든 모델이 먼저라고 보고, "
             "LLM에 보낸 같은 200장으로 손 특징도 다시 채점했습니다. ")
llm_near = f"{llm_row['recall']:.1f}"  # 둥근 값, 면접 숫자는 두 개까지
interview += (f"학습 데이터가 있는 8종 분류에서 LLM은 결함 재현율이 약 "
              + (f"{llm_near}에 그쳐 같은 200장의 손 특징을 넘지 "
                 "못해 쓰지 않습니다. " if not is_win(llm_8) else
                 f"{llm_near}에 이르러 같은 200장의 손 특징을 "
                 "넘었습니다. "))
if is_win(c) and catch is not None:
    interview += ("데이터가 없는 새 불량은 LLM을 첫 분류 후보로 쓰되 "
                  f"재현율이 약 {near}라 사람이 다시 보고, 예시가 "
                  f"{catch}장쯤 모이면 손 특징 모델로 바꾸겠습니다.")
elif is_win(c):
    interview += ("데이터가 없는 새 불량은 LLM을 첫 분류 후보로 쓰되 "
                  f"재현율이 약 {near}라 사람이 다시 보게 하겠습니다.")
else:
    interview += ("데이터가 없는 새 불량도 예시 몇 장으로 손 특징을 "
                  "다시 배우는 쪽을 고르겠습니다.")
print(verdict)
print(interview)
# 보조: 8종 판정이 아슬아슬할 때만 짝지은 부트스트랩 구간
if is_close(llm_8, base):
    mid_pred = answers[answers["run"] == mid["회차"]].set_index("id")
    boot = bootstrap_recall(y200, mid_pred.loc[test_200, "pred"],
                            same["손 특징"])
    llm_8["bootstrap"] = boot
    print(f"LLM − 손 특징(같은 200장 다시 뽑기 {boot['n']:,}번): 차이 "
          f"95% 구간 {boot['low']:+.3f}~{boot['high']:+.3f}, "
          f"LLM이 더 높을 비율 {boot['a_higher']:.0%}")
else:
    print("LLM: 아슬아슬하지 않아 부트스트랩 생략")
scenarios = [
    {"scenario": "8종 분류", "verdict": verdict_8, "checks": checks,
     "revisit": revisit_8, "caveat": caveat},
    {"scenario": "새 불량", "verdict": verdict_new, "checks": [c],
     "revisit": revisit_new, "caveat": None}]
record_verdict(
    2, 5, compare, verdict, interview,
    models={"전통 ML": f"손 특징 10개 + {hand_name}",
            "딥러닝": middle["models"]["딥러닝"],
            "LLM": f"{GEMINI_MODEL} {chosen}(그림 + JSON 스키마)"},
    task="웨이퍼 맵 불량 패턴 분류(정상 + 결함 8종)와 새 불량",
    data="MIR-WM811K 라벨 있는 172,950장, 로트 단위 60/20/20",
    checks=[{**ch, "scenario": s["scenario"]} for s in scenarios
            for ch in s["checks"]],
    stage="최종", scenarios=scenarios, revisit=revisit, caveat=caveat,
    assumptions={"LLM 표본": "테스트 200장(결함 8종 20장씩 + 정상 40장)",
                 "새 불량": f"{NEW_DEFECT}를 학습에서 뺌, "
                          f"잴 맵 {c['same_n']}장",
                 "few-shot 예시": "학습 세트에서 패턴마다 1장(9장)",
                 "그림": "32×32를 256×256으로(가장 가까운 칸)",
                 "이미지 해상도": "API 기본값", "모델": GEMINI_MODEL,
                 "비용": "유료 단가로 계산한 값",
                 "라벨": "원래 라벨로 채점(의심 표본은 참고 줄)"},
    packages=("scikit-learn", "torch", "google-genai", "scipy",
              "pillow"))
print("1줄째: 3장 판정 · 2줄째: 4장 중간 판정(저장소 기본값)")
