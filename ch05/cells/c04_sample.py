import numpy as np
from review_kit import CLASSES, class_rows, guide_text, wafer_parts
from review_kit import wafer_png

# LLM에 보낼 테스트 맵: 결함 8종 20장씩 + 정상 40장 = 200장(seed 고정)
sizes = {0: 40, **dict.fromkeys(range(1, 9), 20)}
test_200 = class_rows(y, test_rows, sizes)
# 새 불량 장면용 Donut 40장(앞 20장은 위 200장에 든 것과 같다)
donut_40 = class_rows(y, test_rows, {CLASSES.index("Donut"): 40})
llm_rows = np.union1d(test_200, donut_40)
# 방식(zero/few)을 고를 검증 맵 9종 × 10장
valid_90 = class_rows(y, valid_rows, dict.fromkeys(range(9), 10))
# few-shot 예시: 학습 세트(테스트와 다른 로트)에서 패턴마다 1장
example_rows = class_rows(y, train_rows, dict.fromkeys(range(9), 1))
examples = [(CLASSES[y[r]], maps[r]) for r in example_rows]
print(f"LLM에 보낼 맵: 테스트 {len(llm_rows)}장, 검증 {len(valid_90)}장")
print(guide_text())  # 프롬프트 머리: 할 일 + 패턴 9종 풀이
png = wafer_png(maps[test_200[0]])  # 32×32를 256×256으로 키운 PNG
print(f"맵 한 장: PNG {len(png):,}바이트")
parts = wafer_parts(maps[test_200[0]], examples)
texts = sum(isinstance(part, str) for part in parts)
print(f"few-shot 한 번에 보내는 것: 글 {texts}개, "
      f"그림 {len(parts) - texts}장(예시 9 + 물을 맵 1)")
