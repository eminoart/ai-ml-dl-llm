# c06_data
# 검증 PC 몇 초: 테스트 분할 Parquet 하나(약 60MB)만 받는다
from review_kit.speech import fetch_zeroth, read_zeroth, same_utts

path = fetch_zeroth()
utts, sounds = read_zeroth(path)  # sounds: {발화 id: 16kHz 배열}
same_utts(utts)
length = utts["seconds"]
print(f"발화 길이: 가장 짧은 {length.min():.1f}초 · 가운데 "
      f"{length.median():.1f}초 · 가장 긴 {length.max():.1f}초 · "
      f"30초 넘는 발화 {(length > 30).sum()}개")
# 흔들림 범위: 화자 10명을 번호 순서로 2명씩 5조각
print(utts.assign(조각=parts.to_numpy()).groupby("조각").agg(
    화자=("speaker", lambda s: sorted(set(s))), 발화=("id", "size")))
