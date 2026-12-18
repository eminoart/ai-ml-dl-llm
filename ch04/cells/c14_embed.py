# 검증 PC(CPU 4코어) 처음 한 번 약 2분(+가중치 받기), 다음부터 몇 초
import time
import numpy as np
from review_kit import cache_folder, embed, load_resnet
from review_kit.cnn import device_label

# 사진(ImageNet)으로 미리 배운 ResNet-18로 맵마다 512칸 숫자 묶음
# (특징 벡터, 임베딩)을 뽑는다. 처음 한 번만 뽑아 캐시에 저장한다
path = cache_folder() / "resnet18-64.npz"
if not path.exists():
    start = time.perf_counter()
    resnet = load_resnet(device)  # 처음엔 가중치(약 45MB)를 받는다
    vectors = embed(maps, resnet)  # 맵을 64×64, 세 채널로 바꿔 넣음
    np.savez(path, vectors=vectors, device=device_label(device),
             seconds=time.perf_counter() - start)
saved = np.load(path)
vectors, embed_seconds = saved["vectors"], float(saved["seconds"])
embed_device = str(saved["device"])
print("특징 벡터:", vectors.shape, f"/ 뽑는 데 {embed_seconds:.0f}초"
      f"({embed_device})")
print("첫 맵의 앞 5칸:", vectors[0, :5].round(3))
