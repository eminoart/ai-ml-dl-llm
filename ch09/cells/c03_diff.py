# c03_diff
from review_kit import diff_plot
from review_kit.speech import align, normalize_ko

# 한 발화로 보기: 정답은 숫자를 한글로 읽은 대로 적혀 있다
one = "105_003_0565"
print("정답 :", refs[one])
for name, h in hyps.items():
    print(f"{name}:", h[one].strip())
# 정규화 단계마다 정답과 받아쓴 글이 어떻게 바뀌나(whisper-small)
heard = hyps["whisper-small"][one]
for level in config.CER_LEVELS:
    print(f"{level:>6}: {normalize_ko(refs[one], level)} | "
          f"{normalize_ko(heard, level)}")
diff_plot({name: align(normalize_ko(refs[one], "basic"),
                       normalize_ko(h[one], "basic"))
           for name, h in hyps.items()},
          "띄어쓰기·문장부호를 지운 뒤 틀린 글자(빨강 바꿔 씀 · "
          "주황 끼어듦 · 회색 빠짐)")
