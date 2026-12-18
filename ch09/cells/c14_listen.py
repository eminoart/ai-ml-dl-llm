# c14_listen
from review_kit.speech import listen_table, score_recordings

# 사람 귀: 저자 2명이 12개(6문장 × 2모델)를 모델 이름을 가리고 들은 점수
listening = listen_table()
if listening is not None:
    show(listening)
# 작가가 읽은 콜센터 대본 26문장(녹음이 오면 같은 함수로 채점)
recorded = score_recordings(asrs)
if recorded is not None:
    show(recorded)
