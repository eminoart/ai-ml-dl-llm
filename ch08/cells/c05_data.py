# 검증 PC 약 2분: 받기(약 2.43GB) 약 85초 + 지문 확인 + 풀기 약 40초.
# 이미 풀어 두었으면 몇 초. 코랩 세션 디스크에 둔다(약 5.7GB 필요)
from review_kit import config
from review_kit.audio import (fetch_speech, make_samples, same_samples,
                              shared_speakers, speech_table,
                              split_counts)
from review_kit.report import show

folder = fetch_speech()  # data/speech_commands_v0.02
table = speech_table(folder)  # 단어 녹음 105,829개의 id·화자·세트
# 세트는 배포처 목록 두 개(validation_list·testing_list)로 정한다
show(split_counts(table))
print(f"세트 사이 겹친 화자: 학습·검증 "
      f"{shared_speakers(table, '학습', '검증')}명 · 학습·테스트 "
      f"{shared_speakers(table, '학습', '테스트')}명")
# 학습은 갈래마다 1,000건, 검증 900건·테스트 1,000건은 ARS 비율로.
# 무음은 잡음 파일 6개에서 책이 자른 1초 조각이다
samples = make_samples(table, folder)
same_samples(samples)  # 책과 다르면 여기서 멈춘다
