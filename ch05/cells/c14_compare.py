import datetime
import pandas as pd
from review_kit import (GEMINI_MODEL, recall_plot, recall_table,
                        rows_from_record, save_compare, seconds_text,
                        show_checks)
from review_kit.compare import judge, read_verdicts
from review_kit.report import show

RECALL = "결함 8종 평균 재현율"
# 4장 판정 기록(2줄째)의 2부 중간 표를 읽고, 'LLM 5장에서' 줄을 채운다
middle = read_verdicts().query("chapter == 4").iloc[0]
rows = rows_from_record(middle)[:-1]
rows[1]["short"] = hand_name  # 전통 ML(손 특징) 줄
order = llm_runs.sort_values(RECALL)
mid = order.iloc[1]  # 세 번 중 가운데 회차
hand_200 = defect_recall(y200, same["손 특징"])
calls = int(answers["tries"].sum())
llm_row = {
    "name": "LLM(제미나이, 이미지 + "
            + ("설명만)" if shots is None else "예시 9장)"),
    "kind": "LLM", "short": "LLM",
    "recall": mid[RECALL], "low": order[RECALL].min(),
    "high": order[RECALL].max(),
    # 판정 주 규칙: 같은 200장 손 특징 값이 LLM 3회 범위 안인가
    "base_same": hand_200, "same_n": len(test_200), "runs": len(order),
    "count_word": "장",
    "false_alarm": mid["정상→불량 비율"], "accuracy": mid["정확도"],
    "time": seconds_text(mid["호출 시간(초)"]) + "(호출 200번)",
    "cost": f"호출 {calls}번 · 약 ${dollars:.2f}(유료 단가로 계산) · "
            "조정: "
            f"검증 호출 {2 * len(valid_90)}번",
    "explain": "답마다 이유 문장(검증 안 된 설명)"}
rows.append(llm_row)
compare = recall_table(rows, show_table=False)  # 저장·판정 기록용
# 출력 표에만 참고 줄을 붙인다(CSV·판정 기록에는 넣지 않음)
same_line = dict.fromkeys(compare.columns, "-")
same_line.update({"방법": "(참고) 전통 ML, LLM과 같은 200장",
                  RECALL: f"{hand_200:.3f}"})
show(pd.concat([compare, pd.DataFrame([same_line])]))
checks = [*middle["checks"], judge(llm_row, rows[1], True, "")]
show_checks(checks, hand_name)
# 표 아래 작은 줄: LLM과 같은 200장으로 다시 채점한 4장 두 모델
cnn_200 = [defect_recall(y200, same[f"CNN seed {s}"]) for s in cnn_runs]
print(f"같은 200장: 손 특징 {hand_200:.3f} · 작은 CNN "
      f"{min(cnn_200):.3f}~{max(cnn_200):.3f}(seed 3번)")
per_call = mid["호출 시간(초)"] / len(test_200)
print(f"n={len(y_test):,}장(테스트 세트 전체), LLM만 n="
      f"{len(test_200)}(결함 8종 20장씩 + 정상 40장) · LLM 형식 깨짐 "
      f"{int((~answers['ok']).sum())}건 · {GEMINI_MODEL} · 그림 "
      f"256×256(32×32 확대) · 실행 {datetime.date.today().isoformat()}")
print(f"테스트 {len(y_test):,}장을 다 보내면(계산값): 순차 호출 약 "
      f"{per_call * len(y_test) / 3600:.1f}시간 · 유료 단가로 계산하면 "
      f"약 ${dollars / calls * len(y_test):.0f}")
print("키 등급·한도는 AI Studio에서 확인. 무료 등급이면 하루 한도에 "
      "따라 며칠에 나눠 돌릴 수 있음(make_llm_saved.py는 이어 받기 됨)")
# 막대: 4장 세 방법·LLM + 참고로 LLM과 같은 200장의 손 특징
bars = rows[1:] + [{"name": "(참고) 손 특징, LLM과 같은 200장",
                    "recall": hand_200, "low": None, "high": None}]
recall_plot([r["name"] for r in bars], [r["recall"] for r in bars],
            [r["low"] for r in bars], [r["high"] for r in bars],
            "2부 최종 비교: 결함 8종 평균 재현율(LLM만 200장 표본)")
save_compare(compare, "ch05-compare")
