import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from review_kit import SEED, preprocess, to_tensor

# 같은 seed·같은 버전·같은 CPU 환경이면 같은 숫자가 나온다
torch.manual_seed(SEED)
# 숫자 열 크기 맞추기 + 원-핫(학습 세트로만 배운다) → float32 텐서
# 텐서: torch가 계산에 쓰는 숫자 배열
prep = preprocess(X_train.columns).fit(X_train)
xt, yt = to_tensor(prep.transform(X_train), y_train)
xv, yv = to_tensor(prep.transform(X_valid), y_valid)
# 입력 72칸 → 32칸 → 16칸 → 1칸(살 가능성 점수)
# ReLU: 음수는 0으로 바꾸는 층. 층을 겹쳐 쌓는 뜻이 생긴다
net = nn.Sequential(nn.Linear(xt.shape[1], 32), nn.ReLU(),
                    nn.Linear(32, 16), nn.ReLU(),
                    nn.Linear(16, 1))
loss_fn = nn.BCEWithLogitsLoss()  # 점수를 확률로 바꿔 정답과 견줌
# Adam: 학습률 lr(한 번에 옮기는 폭)에 따라 가중치를 고치는 방법
opt = torch.optim.Adam(net.parameters(), lr=0.001)
# 학습 세트를 64건씩 섞어 나눠 준다
loader = DataLoader(TensorDataset(xt, yt), batch_size=64, shuffle=True)
print("입력 칸 수:", xt.shape[1], "/ 학습 방문 수:", xt.shape[0])
