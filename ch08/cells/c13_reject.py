from review_kit import reject_plot
from review_kit.audio import (ars_cost_1000, ars_rates, decide,
                              reject_table)

# 거절 임곗값: 확신이 낮으면 상담원에게 넘긴다. 세 방법 모두
# 검증 세트에서 고른 값(점)과, 임곗값 없이(0) 다 처리했을 때
picks = {"MFCC": mfcc_pick, "wav2vec2": w2v_pick, "LLM": llm}
curves = {}
for name, pick in picks.items():
    curves[name] = reject_table(pick["y"], pick["answer"], pick["sure"])
    no_cut = decide(pick["answer"], pick["sure"], 0)
    print(f"{name}: 임곗값 {pick['cut']:.2f} → 1,000건당 "
          f"{pick['cost']:,}원(잘못 {pick['잘못']:.1%}) / 임곗값 없이 "
          f"{ars_cost_1000(pick['y'], no_cut):,}원(잘못 "
          f"{ars_rates(pick['y'], no_cut)['잘못']:.1%})")
reject_plot(curves, {n: p["cut"] for n, p in picks.items()},
            "거절 임곗값을 올리면 잘못 알아들음은 줄고 넘김은 는다"
            "(테스트 1,000건)")
