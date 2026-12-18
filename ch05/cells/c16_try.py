# 검증 PC(CPU 4코어) 약 30초: 손 특징 모델을 10번 다시 배운다
from review_kit import catch_up, holdout_scores, new_defect_check
from review_kit import recall_of

# 앞 절 셀(c10)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("answers", "new_check")):
    raise RuntimeError("고쳐 보기는 c10 셀까지 먼저 실행하세요")

# 고쳐 보기: 학습에서 뺄 패턴을 바꿔 새 불량 판정을 다시 낸다(키 없이)
NEW_DEFECT = "Scratch"  # "Donut"으로 두면 앞 절과 같은 숫자
try_kind = CLASSES.index(NEW_DEFECT)
# LLM에 보낸 맵 중 그 패턴(Scratch 20장, Donut 40장으로 패턴마다 다름)
try_ids = llm_rows[y[llm_rows] == try_kind]
try_curve, _ = holdout_scores(holdout_model, feats, y, train_rows,
                              np.union1d(try_ids, test_200), try_kind)
span = try_curve.groupby("예시(장)")["재현율"].agg(["min", "max"])
print(span.to_string(float_format="{:.3f}".format))
try_llm = recall_of(answers, try_ids, try_kind)  # LLM은 저장 응답 그대로
try_check = new_defect_check(try_curve, try_llm, llm_k, f"LLM {chosen}",
                             len(try_ids))
try_catch = catch_up(try_curve, try_check["low"])
print(f"{NEW_DEFECT} {len(try_ids)}장: 예시 {llm_k}장 손 특징 "
      f"{try_check['base_same']:.3f} 대 LLM 3회 {try_check['low']:.3f}"
      f"~{try_check['high']:.3f} → {try_check['result']}, 손 특징이 "
      "닿는 예시 " + (f"{try_catch}장" if try_catch is not None
                     else "20장까지 없음"))
print(f"Donut일 때: {new_check['result']}, 닿는 예시 "
      + (f"{catch}장" if catch is not None else "20장까지 없음"))
