# c15_compare
import datetime
from review_kit import GEMINI_MODEL, save_compare
from review_kit.compare import boot_text
from review_kit.video import (bootstrap_events, bootstrap_videos,
                              judge_video, review_share, score_events,
                              video_table, watch_all)

# 세 방법: 정답 A의 비용, 범위는 정답 A·B(제미나이는 × 3회)
methods = {"움직임 규칙": [motion_pred], "임베딩 찾기": [embed_pred],
           "제미나이": llm_runs}
found = {name: cost_range(preds, truths, seconds)
         for name, preds in methods.items()}
no_fee = "API 요금 0원(서버 비용 별도)"  # 서버·GPU 비용은 따로 든다


def method_row(name, label, kind, time_text, fee, explain):
    """비교표 한 줄(판정 칸은 아래에서 채운다)"""
    main = found[name]["main"]
    preds = methods[name][found[name]["run"] - 1]
    return {"name": label, "kind": kind, "short": name,
            "cost": main["cost"], "low": found[name]["low"],
            "high": found[name]["high"],
            "found": f"{main['found']}/{main['truth']}",
            "false": main["false"],
            "share": review_share(preds, seconds),
            "time": time_text, "fee": fee, "explain": explain}


# 기준선: 사람이 영상 전체를 본다(정답 A·B 어느 쪽이든 놓침 0)
watch = watch_all(truth, tests)
everything = {"name": "기준선(영상 전체를 사람이 봄)", "kind": "사람",
              "short": "사람이 전부 봄", "cost": watch["cost"],
              "low": watch["cost"], "high": watch["cost"],
              "found": f"{len(truth)}/{len(truth)}", "false": "-",
              "share": 100.0, "time": "영상 길이 그대로",
              "fee": "사람 시간"}
base = method_row("움직임 규칙", "움직임 규칙(프레임 차이)", "전통",
                  f"{cpu_minute['움직임 규칙']:.1f}초(CPU)", no_fee,
                  "움직임 곡선과 임곗값")
base["verdict"] = "5부 기준"
deep = method_row("임베딩 찾기", "ResNet-18 임베딩 찾기", "딥러닝",
                  f"{cpu_minute['임베딩 찾기']:.1f}초(CPU)", no_fee,
                  "가장 닮은 예시 프레임")
llm_row = method_row("제미나이", f"제미나이 영상({llm_middle}회차)",
                     "LLM", f"{llm_minute:.1f}초(호출)",
                     f"${fee_minute:.5f} / 약 {won(fee_month):,}원",
                     "장면마다 이유 문장(맞는지는 따로 확인)")
rows = {"움직임 규칙": base, "임베딩 찾기": deep, "제미나이": llm_row}
# 다시 뽑기(결정 145·E42, 5,000번, seed 42): 정답 사건은 두 방법을
# 짝지어, 다시 볼 구간은 방법마다 따로(층을 나눔)
boots = {name: bootstrap_events(found[name]["main"],
                                found["움직임 규칙"]["main"], seconds)
         for name in ("임베딩 찾기", "제미나이")}
deep_check = judge_video(deep, base, boots["임베딩 찾기"])
llm_check = judge_video(llm_row, base, boots["제미나이"])
deep["verdict"], llm_row["verdict"] = (deep_check["result"],
                                       llm_check["result"])
# 기준선과도 견준다: AI가 사람이 전부 보는 것보다 싼가(결정 E37).
# 기준선의 다시 볼 시간(영상 전체)은 고정값이라 다시 뽑지 않는다
all_boots = {name: bootstrap_events(found[name]["main"], watch, seconds)
             for name in rows}
all_checks = {name: judge_video(row, everything, all_boots[name])
              for name, row in rows.items()}
for name, row in rows.items():
    row["vs_all"] = all_checks[name]["result"]
table = video_table([everything, base, deep, llm_row])
for name in boots:
    print(f"{name} − 움직임 규칙: 단위 {boots[name]['units']}개 "
          f"층별 다시 뽑기 {boot_text(boots[name])}")
for name in rows:
    print(f"{name} − 사람이 전부 봄: 단위 {all_boots[name]['units']}개 "
          f"층별 다시 뽑기 {boot_text(all_boots[name])}")
# 참고: 영상 5편을 묶음으로 다시 뽑기(편이 적어 거친 값, 판정에 안 씀)
for name in boots:
    clips = bootstrap_videos(found[name]["main"],
                             found["움직임 규칙"]["main"], truth)
    print(f"(참고) {name} − 움직임 규칙: 영상 {clips['units']}편 묶음 "
          f"다시 뽑기 {boot_text(clips)}")
# 참고: 제미나이 대표 회차를 바꾸면(회차마다 − 움직임 규칙, 층별)
run_boots = [bootstrap_events(score_events(p, truth, seconds),
                              found["움직임 규칙"]["main"], seconds)
             for p in llm_runs]
print("(참고) 제미나이 회차별 − 움직임 규칙: " + " · ".join(
    f"{i}회 {b['low']:+,}~{b['high']:+,}원"
    for i, b in enumerate(run_boots, 1)))
per_hour = len(truth) / (seconds / 3600)
print(f"n=채점 영상 {len(tests)}편 · {seconds}초 · 위험 장면 "
      f"{len(truth)}건(정답 A, B는 {len(truths['B'])}건, 1시간에 약 "
      f"{per_hour:,.0f}건꼴) · 실행 {datetime.date.today()}")
print(f"범위: 정답 A·B(거리 {config.NEAR_GAPS['A']}·"
      f"{config.NEAR_GAPS['B']}픽셀), 제미나이는 × 3회 · 찾음: 종류가 "
      f"같고 1초 이상 겹치거나 시작 ±{config.MATCH_TOL:.0f}초 · 다시 볼 "
      "구간 안에 통째로 든 정답은 놓침으로 세지 않음")
print(f"가정(출처 없는 책의 가정): 놓침 1건 {config.MISS_COST:,}원 · "
      f"사람이 영상 1시간을 보는 값 {config.REVIEW_HOUR_COST:,}원"
      f"(AI가 올린 구간을 앞뒤 {config.REVIEW_PAD:.0f}초씩 넓혀 다시 봄)")
print(f"모델: resnet18 IMAGENET1K_V1 · {GEMINI_MODEL}(1fps, 소리 없음) "
      f"· 단가 확인 {VIDEO_PRICE_DATE} · 환율 {WON_PER_DOLLAR:,}원/달러"
      f"({RATE_DATE})")
print("영상: 책의 코드가 만든 합성 창고 영상(실제 카메라의 질감·가림·"
      "화질 문제 없음)")
save_compare(table, "ch10-compare")
