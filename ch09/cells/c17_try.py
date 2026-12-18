# c17_try
# 검증 PC 몇 초: 다시 받아쓰지 않고 저장한 글을 다시 채점만 한다
from review_kit.speech import part_cers

# 앞 절 셀(c16)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("llm_vs_small",
                                          "small_check")):
    raise RuntimeError("고쳐 보기는 c16 셀까지 먼저 실행하세요")

# 고쳐 보기: 정규화에 '숫자를 한글로 읽기'까지 넣으면?
LEVEL = "number"  # 판정 셀은 "basic"
again = {}
for name, h in hyps.items():
    table = cer_table(refs, h, LEVEL)
    found = part_cers(table, parts)
    again[name] = (table, dict(name=name, kind="-", low=min(found),
                               high=max(found)))
    print(f"{name}: CER {total_cer(table):.1f}%(범위 {min(found):.1f}~"
          f"{max(found):.1f}) · {config.CER_MAIN}일 때 "
          f"{cers[name]:.1f}%")
pairs = {"whisper-small − tiny": (small_name, config.STT_BASE,
                                  small_check),
         "제미나이 − small": (llm_name, small_name, llm_vs_small)}
for label, (a, b, before) in pairs.items():
    boot = bootstrap_cer(again[a][0], again[b][0])
    check = judge_cer(again[a][1], again[b][1], boot)
    print(f"{LEVEL}: {label} '{check['result']}' · "
          f"{config.CER_MAIN}일 때 '{before['result']}' "
          f"({boot_cer_text(boot)})")
