# c07_cer
from review_kit.speech import cer, edit_distance

# 글자 오류율(CER) = 고친 글자 수 / 정답 글자 수
ref = "지금은 상담 대기 시간이 약 3분입니다."
heard = " 지금은 상담되기 시간이 약 3분입니다."
for level in config.CER_LEVELS:
    a, b = normalize_ko(ref, level), normalize_ko(heard, level)
    print(f"{level:>6}: 고친 글자 {edit_distance(a, b)}개 / 정답 "
          f"{len(a)}글자 = CER {cer(a, b):.1%}")
# 공개 음성의 정답은 숫자를 한글로 읽어 적었다
ref, heard = "천 구백 팔십 일 년", "1981년"
for level in config.CER_LEVELS:
    a, b = normalize_ko(ref, level), normalize_ko(heard, level)
    print(f"{level:>6}: {a!r} 대 {b!r} → CER {cer(a, b):.1%}")
