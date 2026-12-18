from review_kit import bootstrap_recall, is_close, is_win
from review_kit import record_verdict
from review_kit.compare import topic, verdict_lines


def mixed(check, row, base):
    """규칙 표기는 갈렸는데 손 특징 테스트 값이 그 방법 범위 안인가"""
    inside = row["low"] <= base["recall"] <= row["high"]
    return inside and check["result"] != "흔들림 안"


def recall_said(check, row, base):
    """방법 하나의 재현율 차이를 쉬운 말로(규칙 표기는 괄호에만)"""
    name = check["short"] + topic(check["short"])
    if mixed(check, row, base):
        return (f"{name} 범위끼리는 {abs(check['overlap']):.3f} "
                f"떨어졌지만(규칙 표기 '{check['result']}') 손 특징 "
                f"테스트 값이 그 범위({row['low']:.3f}~"
                f"{row['high']:.3f}) 안이라 재현율 차이를 가를 수 "
                "없습니다.")
    if check["result"] == "흔들림 안":
        return (f"{name} 손 특징과 재현율 차이를 가를 수 없습니다"
                "(규칙 표기 '흔들림 안').")
    more = "높습니다" if is_win(check) else "낮습니다"
    return f"{name} 재현율이 손 특징 범위를 넘어 {more}."


def verdict_parts(checks, rows, hand_name):
    """판정 세 마디(본 차이 / 고른 방법 / 다시 볼 조건)와 주의 한 줄"""
    base, cnn = rows[1], rows[2]  # 손 특징 줄, 작은 CNN 줄
    pairs = list(zip(checks, rows[2:4]))
    scores = ", ".join(f"{c['short']} {r['recall']:.3f}"
                       for c, r in pairs)
    seen = (f"결함 8종 평균 재현율은 손 특징 {base['recall']:.3f}, "
            f"{scores}입니다. "
            + " ".join(recall_said(c, r, base) for c, r in pairs))
    won = [c["short"] for c in checks if is_win(c)]
    pick = (f"{'·'.join(won)}입니다." if won else
            f"손 특징 + {hand_name}입니다. '가장자리 고리의 불량 "
            "비율'처럼 이유를 말할 수 있어 골랐습니다.")
    pick += " LLM은 5장에서 더합니다."
    revisit = ("정상 재검이 비싼 현장이면 다시 봅니다. 정상을 불량으로 "
               f"올리는 비율은 작은 CNN {cnn['false_alarm']:.3f}, 손 특징 "
               f"{base['false_alarm']:.3f}입니다.")
    caveat = None
    if mixed(checks[0], cnn, base):  # checks[0]은 작은 CNN
        caveat = (f"작은 CNN '{checks[0]['result']}'은 범위끼리 견준 "
                  f"표기입니다. 손 특징 테스트 값({base['recall']:.3f})"
                  f"이 CNN 범위({cnn['low']:.3f}~{cnn['high']:.3f}) "
                  "안이라 '손 특징이 낫다'로 읽지 않습니다.")
    return verdict_lines(seen, pick, revisit), revisit, caveat


# 판정 규칙: 흔들림 범위를 넘어 이겨야 '필요'
# 4장은 딥러닝 쪽 중간 판정. LLM은 5장에서 이 표에 더한다
verdict, revisit, caveat = verdict_parts(checks, rows, hand_name)
if caveat:  # 12장 지도가 이 칸에 '*'를 붙인다
    checks[0]["caveat"] = caveat
base = rows[1]  # 전통 ML(손 특징) 줄
# 면접 답변의 숫자는 둥근 값 두 개까지: 손 특징과 작은 CNN
cnn = rows[2]  # 작은 CNN 줄
near = f"약 {cnn['recall']:.1f}"
if near == f"약 {base['recall']:.1f}":  # 둥근 값이 같으면 '비슷한'
    near = f"손 특징과 비슷한 {near}"
else:
    near = f"{near}(손 특징 약 {base['recall']:.1f})"
# 정상→불량 비율이 손 특징의 몇 배인지(손 특징이 0이면 비교 못 함)
alarm = base["false_alarm"]
ratio = cnn["false_alarm"] / alarm if alarm else float("inf")
less = "절반 정도" if 0.4 <= ratio <= 0.6 else f"손 특징의 {ratio:.1f}배"
interview = ("사람이 보는 기준을 숫자로 만든 모델이 먼저라고 보고, "
             "로트 단위로 나눈 같은 테스트 세트에서 세 방법을 "
             f"비교했습니다. 작은 CNN은 결함 재현율이 {near}이라 "
             "이기지 못했고, 손 특징은 '가장자리 고리의 불량 비율'"
             "처럼 이유를 말할 수 있어 골랐습니다. 다만 정상을 "
             f"불량으로 올리는 비율은 CNN이 {less}라 재검사가 "
             "비싼 현장이면 다시 보겠습니다.")
print(verdict)
print(interview)
# 보조: 판정이 아슬아슬할 때만 짝지은 부트스트랩 구간
labels = {"작은 CNN": cnn_mid, "전이 학습": "전이 학습"}
for check in checks:
    if not is_close(check, base):
        print(f"{check['short']}: 아슬아슬하지 않아 부트스트랩 생략")
        continue
    boot = bootstrap_recall(y_test, preds[labels[check["short"]]],
                            preds["손 특징"])
    check["bootstrap"] = boot
    print(f"{check['short']} − 손 특징(같은 테스트 맵 다시 뽑기 "
          f"{boot['n']:,}번): 차이 95% 구간 {boot['low']:+.3f}~"
          f"{boot['high']:+.3f}, 더 높을 비율 {boot['a_higher']:.0%}")
record_verdict(
    2, 4, compare, verdict, interview,
    models={"전통 ML": f"손 특징 10개 + {hand_name}",
            "딥러닝": f"작은 CNN(무게 {cnn_label}) / ResNet-18 "
                    "IMAGENET1K_V1 특징 + " + transfer_name,
            "LLM": "5장에서"},
    task="웨이퍼 맵 불량 패턴 분류(정상 + 결함 8종)",
    data="MIR-WM811K 라벨 있는 172,950장, 로트 단위 60/20/20",
    checks=checks, stage="중간", revisit=revisit, caveat=caveat,
    assumptions={"학습 세트 정상 남긴 비율": NORMAL_KEEP,
                 "맵 크기": "32×32(가장 가까운 칸)",
                 "전이 학습 입력": "64×64 세 채널",
                 "CNN 손실 무게": cnn_label,
                 "손 특징 무게": hand_name, "분할": "로트 단위"},
    packages=("scikit-learn", "torch", "torchvision", "scipy"))
print("1줄째: 3장 판정(저장소 기본값)")
