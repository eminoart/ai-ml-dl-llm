import datetime
from review_kit import (GEMINI_MODEL, bootstrap_diff, front_plot,
                        front_table, save_compare)
from review_kit.audio import ars_cost_1000, ars_costs, ars_rates
from review_kit.compare import judge

# 기준선 두 줄: 지금 운영(모두 넘김), 가장 많은 답(yes)만 처리
y_test = mfcc_pick["y"]
all_yes = np.full(len(y_test), "yes", dtype=object)
rows = [{"name": "기준선(모두 상담원에게 넘김)", "kind": "기준선",
         "cost_1000": config.HANDOVER_COST * 1000, "low": None,
         "handover": 1.0, "wrong": 0.0, "fee": "0원",
         "verdict": "지금 운영"},
        {"name": "기준선(모두 'yes'로 처리)", "kind": "기준선",
         "cost_1000": ars_cost_1000(y_test, all_yes), "low": None,
         **dict(zip(("handover", "wrong"),
                    ars_rates(y_test, all_yes).values())), "fee": "0원"}]


def method_row(name, kind, pick, folds, run):
    """한 방법의 비교표 줄(범위는 화자 5조각)"""
    return {"name": name, "kind": kind, "cost_1000": pick["cost"],
            "low": min(folds), "high": max(folds),
            "handover": pick["넘김"], "wrong": pick["잘못"], "fee": "0원",
            "time": f"{seconds_text(run.fit_seconds)} / "
                    f"{run.one_seconds:.3f}초(CPU)"}


base = method_row(f"MFCC + {best}", "전통 ML", mfcc_pick, mfcc_folds,
                  mfcc_run)
base["verdict"] = "4부 기준선"
deep = method_row("wav2vec2-base 임베딩 + 로지스틱", "딥러닝", w2v_pick,
                  w2v_folds, w2v_run)
deep["short"] = "딥러닝"
# LLM: 세 회차 중 가운데, 범위는 세 회차의 최소~최대. 같은 1,000건을
# 기준선 답과 짝지어 다시 뽑는다(결정 145, 5,000번, seed 42)
order = llm["runs"]["가정 비용"]
llm_row = {"name": f"LLM(제미나이, {len(test_ids):,}건 × "
                   f"{len(order)}회)", "kind": "LLM", "short": "LLM",
           "cost_1000": llm["cost"], "low": int(order.min()),
           "high": int(order.max()), "handover": llm["넘김"],
           "wrong": llm["잘못"], "base_same": mfcc_pick["cost"],
           "same_n": len(test_ids), "runs": len(order),
           "fee": f"${fee_1000:.3f}(약 {won(fee_1000):,}원)",
           "time": f"- / {wait.median():.2f}초(호출)"}
llm_row["bootstrap"] = bootstrap_diff(*(
    ars_costs(y_test, pick["done"]) for pick in (llm, mfcc_pick)))
# 판정 칸: 4부 기준선(MFCC 대표)과 견준다(결정 118·145)
deep_check, llm_check = judge(deep, base), judge(llm_row, base)
deep["verdict"], llm_row["verdict"] = (deep_check["result"],
                                       llm_check["result"])
front = front_table(rows + [base, deep, llm_row])
print(f"n={len(y_test):,}(테스트, ARS 비율 층화) · 범위: MFCC·wav2vec2는"
      f" 화자 묶음 5조각, LLM은 3회 · 실행 {datetime.date.today()}")
print(f"모델: {config.AUDIO_MODEL[0]}@{config.AUDIO_MODEL[1][:7]} · "
      f"{GEMINI_MODEL} · 단가 확인 {AUDIO_PRICE_DATE} · 환율 "
      f"{WON_PER_DOLLAR:,}원/달러({RATE_DATE})")
print(f"가정(출처 없는 책의 가정): 맞힘 0원, 넘김 "
      f"{config.HANDOVER_COST:,}원, 잘못 알아들음 "
      f"{config.WRONG_COST:,}원 · ARS 비율 yes 40 · no 40 · 모르는 말 "
      "15 · 무음 5%")
print("오염: Speech Commands로 미세 조정된 공개 모델은 쓰지 않음 · "
      "LLM은 학습 데이터가 비공개라 이 녹음을 들었는지 확인할 수 없음")
save_compare(front, "ch08-compare")
front_plot(front, "4부 앞쪽 비교: ARS '예/아니요' 알아듣기",
           skip="기준선(모두 'yes'로 처리)",
           side={name: s["cost"] for name, s in leak.items()},
           side_title="화자 누수(MFCC)")
