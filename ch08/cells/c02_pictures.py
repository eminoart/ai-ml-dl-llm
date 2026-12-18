from review_kit import sound_plot, use_korean_font
from review_kit.audio import read_pictures

use_korean_font()  # 그림의 한글이 보이게
# 서로 다른 두 사람의 'yes'와 'no' 녹음(1초). 녹음을 받지 않고도
# 그리도록 책이 계산해 둔 그림 재료를 읽는다(c06에서 직접 계산)
pictures = read_pictures()
for pic in pictures:
    mel = pic["mel_db"]
    print(f"'{pic['label']}': 1초 = 숫자 16,000개 → 멜 스펙트로그램 "
          f"{len(mel)}칸(소리 높이) × {len(mel[0])}칸(10ms마다)")
sound_plot(pictures, "소리도 그림이 된다(Speech Commands v0.02, "
           "Warden 2018, CC BY 4.0)")
