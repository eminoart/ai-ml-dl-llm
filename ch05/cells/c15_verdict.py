from review_kit import (GEMINI_MODEL, bootstrap_recall, is_close,
                        is_win, record_verdict)
from review_kit.compare import reason_text, topic

# 판정 규칙(결정 118): 흔들림 범위를 넘어 이겨야 '필요'. 두 갈래로 낸다
# ① 학습 데이터가 있는 8종 분류(c14의 checks)
won = [c for c in checks if is_win(c)]
need = ("딥러닝·LLM이 필요 없습니다" if not won else
        "·".join(c["short"] for c in won) + " 쪽이 필요합니다")
base = rows[1]  # 전통 ML(손 특징) 줄
parts = [f"{c['short']}({row['recall']:.3f}){topic(c['short'])} "
         f"{reason_text(c, hand_name)}이라 '{c['result']}'입니다."
         for c, row in zip(checks, rows[2:])]
verdict_8 = (f"학습 데이터가 있는 8종 분류에는 {need}. 결함 8종 평균 "
             f"재현율: 손 특징 {base['recall']:.3f}(흔들림 "
             f"{base['low']:.3f}~{base['high']:.3f}). "
             + " ".join(parts))
# ② 학습 데이터가 없는 새 불량(c10의 new_check, catch)
c = new_check
grounds = (f"{NEW_DEFECT} {c['same_n']}장 재현율: LLM 3회 "
           f"{c['low']:.3f}~{c['high']:.3f}, 같은 예시 {c['shots']}장 "
           f"손 특징 {c['base_same']:.3f}이라 '{c['result']}'입니다.")
if is_win(c):
    near = f"{(c['low'] + c['high']) / 2:.1f}"  # 3회 범위 가운데
    verdict_new = ("학습 데이터가 없는 새 불량은 LLM을 첫 분류 후보로 "
                   f"쓸 만합니다. 다만 재현율이 {near} 안팎이라 사람이 "
                   "다시 봐야 합니다. " + grounds)
    verdict_new += (f" 다만 예시 {catch}장을 모으면 손 특징이 LLM "
                    "범위에 닿습니다." if catch is not None else
                    " 예시 20장을 모아도 손 특징이 LLM 범위에 닿지 "
                    "않았습니다.")
else:
    verdict_new = ("학습 데이터가 없는 새 불량에도 LLM이 필요 없습니다. "
                   + grounds)
verdict = verdict_8 + " " + verdict_new
# 면접 답변: 결정 124 문장으로 시작, 숫자는 둥근 값 두 개까지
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
# 보조(결정 120): 8종 판정이 아슬아슬할 때만 짝지은 부트스트랩 구간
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
    {"scenario": "8종 분류", "verdict": verdict_8, "checks": checks},
    {"scenario": "새 불량", "verdict": verdict_new, "checks": [c]}]
record_verdict(
    2, 5, compare, verdict, interview,
    models={"전통 ML": f"손 특징 10개 + {hand_name}",
            "딥러닝": middle["models"]["딥러닝"],
            "LLM": f"{GEMINI_MODEL} {chosen}(그림 + JSON 스키마)"},
    task="웨이퍼 맵 불량 패턴 분류(정상 + 결함 8종)와 새 불량",
    data="MIR-WM811K 라벨 있는 172,950장, 로트 단위 60/20/20",
    checks=[{**ch, "scenario": s["scenario"]} for s in scenarios
            for ch in s["checks"]],
    stage="최종", scenarios=scenarios,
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
