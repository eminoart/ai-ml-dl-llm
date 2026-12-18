from review_kit import bootstrap_recall, is_close, is_win
from review_kit import record_verdict
from review_kit.compare import reason_text, topic

# 판정 규칙(결정 118): 흔들림 범위를 넘어 이겨야 '필요'
# 4장은 딥러닝 쪽 중간 판정. LLM은 5장에서 이 표에 더한다
won = [c for c in checks if is_win(c)]
need = ("딥러닝이 필요 없습니다" if not won else
        "·".join(c["short"] for c in won) + " 쪽이 필요합니다")
base = rows[1]  # 전통 ML(손 특징) 줄
parts = [f"{c['short']}({row['recall']:.3f}){topic(c['short'])} "
         f"{reason_text(c, hand_name)}이라 '{c['result']}'입니다."
         for c, row in zip(checks, rows[2:4])]
verdict = (f"이 웨이퍼 분류에는 {need}. 결함 8종 평균 재현율: "
           f"손 특징 {base['recall']:.3f}(흔들림 {base['low']:.3f}~"
           f"{base['high']:.3f}). " + " ".join(parts)
           + " LLM은 5장에서 더합니다.")
# 면접 답변의 숫자는 둥근 값 두 개까지(결정 122): 손 특징과 작은 CNN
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
# 보조(결정 120): 판정이 아슬아슬할 때만 짝지은 부트스트랩 구간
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
    checks=checks, stage="중간",
    assumptions={"학습 세트 정상 남긴 비율": NORMAL_KEEP,
                 "맵 크기": "32×32(가장 가까운 칸)",
                 "전이 학습 입력": "64×64 세 채널",
                 "CNN 손실 무게": cnn_label,
                 "손 특징 무게": hand_name, "분할": "로트 단위"},
    packages=("scikit-learn", "torch", "torchvision", "scipy"))
print("1줄째: 3장 판정(저장소 기본값)")
