from review_kit import use_korean_font, wafer_gallery

use_korean_font()  # 그림의 한글이 보이게
# 패턴마다 한 장씩: 흰색 바깥, 연보라 정상 칩, 남색 불량 칩
wafer_gallery(maps, info)
# 맵 한 장은 32×32칸, 칸 값은 0(바깥)·1(정상 칩)·2(불량 칩)
print(maps[0][14:18, 8:24])
