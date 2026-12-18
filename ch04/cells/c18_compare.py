import datetime
import time
from review_kit import recall_table, save_compare, seconds_text
from review_kit import show_checks, verdict_checks
from review_kit.compare import package_versions

RECALL = "결함 8종 평균 재현율"
score = final.set_index("방법")
cnn_order = score.filter(like="CNN", axis=0).sort_values(
    RECALL).index
cnn_mid = cnn_order[1]  # 세 번 중 가운데 값
mid_model = cnn_runs[int(cnn_mid.split()[-1])]
start = time.perf_counter()
hand.predict(X_test)  # 손 특징 대표의 테스트 예측 시간을 잰다
hand_time = tuned.set_index("모델").loc[hand_name, "학습 시간(초)"]
hand_time += time.perf_counter() - start
fit_time = transfer_tuned.set_index("모델").loc[transfer_name,
                                               "학습 시간(초)"]


def row_of(name, label, kind, short, low, high, **extra):
    """비교표 한 줄: 테스트 세트 점수(final) + 흔들림 범위"""
    return {"name": name, "kind": kind, "short": short, "low": low,
            "high": high, "recall": score.loc[label, RECALL],
            "false_alarm": score.loc[label, "정상→불량 비율"],
            "accuracy": score.loc[label, "정확도"], **extra}


cnn_scores = score.loc[cnn_order, RECALL]
rows = [
    row_of("기준선(전부 정상)", "기준선", "기준선", "기준선", None, None,
           time="-", cost="0원 · 조정 없음", explain="-"),
    row_of(f"전통 ML(손 특징 + {hand_name})", "손 특징", "전통 ML",
           hand_name, min(hand_folds), max(hand_folds),
           time=seconds_text(hand_time) + "(CPU)",
           cost="0원(코랩 무료) · 조정 "
                + seconds_text(tuned["학습 시간(초)"].sum()),
           explain="특징별 순열 중요도"),
    row_of(f"딥러닝(작은 CNN, 무게 {cnn_label})", cnn_mid, "딥러닝",
           "작은 CNN", cnn_scores.min(), cnn_scores.max(),
           time=seconds_text(mid_model.seconds)
                + f"({mid_model.settings['trained_on']})",
           cost="0원(코랩 무료) · 조정 "
                + seconds_text(sum(m.seconds for m in cnns.values())),
           explain="따로 도구가 필요함"),
    row_of("딥러닝(전이 학습, ResNet-18 특징 + 로지스틱)", "전이 학습",
           "딥러닝", "전이 학습", min(transfer_folds),
           max(transfer_folds),
           time=seconds_text(embed_seconds + fit_time)
                + f"({embed_device} 특징 뽑기 포함)",
           cost="0원(코랩 무료) · 조정 " + seconds_text(
               transfer_tuned["학습 시간(초)"].sum()),
           explain="따로 도구가 필요함"),
    {"name": "LLM(제미나이, 이미지 입력)", "kind": "LLM", "low": None,
     "recall": None},
]
compare = recall_table(rows)
checks = verdict_checks(rows, higher_is_better=True, unit="")
show_checks(checks, hand_name)
# 패턴마다 재현율(CNN은 가운데 seed)
per_class = class_recall(y_test, {
    "손 특징": preds["손 특징"], "작은 CNN": preds[cnn_mid],
    "전이 학습": preds["전이 학습"]})
vision = package_versions(("torchvision",))["torchvision"]
print(f"n={len(y_test):,}장(테스트 세트 전체, 로트 단위 분할, 결함 "
      f"{int((y_test > 0).sum()):,}장) · 학습 세트 정상 "
      f"{1 - NORMAL_KEEP:.0%} 덜어 냄 · 맵 32×32 · CNN 3회 범위, "
      "손 특징·전이 학습 로트 5조각 범위 · 실행 "
      f"{datetime.date.today().isoformat()} · resnet18(ImageNet "
      f"가중치, torchvision {vision}) · 장치 {embed_device}")
save_compare(compare, "ch04-compare")
