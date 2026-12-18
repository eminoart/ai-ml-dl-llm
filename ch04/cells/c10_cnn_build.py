import torch
from torch import nn
from review_kit import SEED, pick_device, to_images

device = pick_device()  # GPU가 있으면 "cuda", 없으면 "cpu"
print("장치:", device)
torch.manual_seed(SEED)
net = nn.Sequential(
    # 3×3 창 16개가 맵 위를 한 칸씩 미끄러지며 무늬를 찾는다(합성곱)
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),  # 2×2마다 가장 큰 값만 남긴다(최대 풀링)
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),  # 32장 × 8 × 8 = 2,048개 숫자를 한 줄로 편다
    nn.Linear(32 * 8 * 8, 64), nn.ReLU(),
    nn.Linear(64, 9))  # 패턴 9개의 점수
x = to_images(maps[train_rows[:4]])  # 맵 4장, 칸 값 0·0.5·1
print("입력", tuple(x.shape))
for layer in net:  # 층을 하나씩 지나며 모양이 어떻게 바뀌나
    x = layer(x)
    if not isinstance(layer, nn.ReLU):
        print(f"{type(layer).__name__:>9} → {tuple(x.shape)}")
print("배울 숫자(가중치) 수:", sum(p.numel() for p in net.parameters()))
