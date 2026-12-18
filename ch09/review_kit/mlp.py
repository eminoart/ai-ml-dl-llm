"""3장 딥러닝: PyTorch로 쌓은 작은 신경망(MLP)

셀(c09·c10)에서 한 번 보인 코드를 함수로 감싼 것이다.
같은 seed·같은 버전·CPU에서는 셀과 같은 숫자가 나온다
"""
import copy
import time

import numpy as np
import pandas as pd

from .config import SEED
from .model import preprocess

HIDDEN = (32, 16)  # 숨은 층 두 개의 칸 수
BATCH = 64  # 한 번 고칠 때 보는 방문 수
RATE = 0.001  # Adam 학습률
EPOCHS = 50  # 학습 세트를 처음부터 끝까지 도는 횟수의 최대


def to_tensor(X, y=None):
    """배열을 float32 텐서로. y는 (행 수, 1) 모양으로 바꾼다"""
    import torch

    xt = torch.tensor(np.asarray(X, dtype=np.float32))
    if y is None:
        return xt
    yt = torch.tensor(np.asarray(y, dtype=np.float32)).reshape(-1, 1)
    return xt, yt


def make_net(inputs):
    """입력 → 32칸 → 16칸 → 1칸(살 가능성 점수, 로짓)"""
    from torch import nn

    return nn.Sequential(nn.Linear(inputs, HIDDEN[0]), nn.ReLU(),
                         nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
                         nn.Linear(HIDDEN[1], 1))


def measure(net, loss_fn, xt, yt, xv, yv):
    """학습·검증 손실(배우지 않고 재기만 한다)"""
    import torch

    net.eval()
    with torch.no_grad():
        return loss_fn(net(xt), yt).item(), loss_fn(net(xv), yv).item()


class MlpModel:
    """전처리 + 신경망. predict_proba는 scikit-learn 모델과 같은 모양"""

    def __init__(self, prep, net, history, seconds):
        self.prep, self.net = prep, net
        self.history = history  # 에폭·학습 손실·검증 손실 표
        self.seconds = seconds  # 학습에 걸린 초
        best = history["검증 손실"].idxmin()
        self.best_epoch = int(history.loc[best, "에폭"])

    def predict_proba(self, X):
        import torch

        self.net.eval()
        with torch.no_grad():
            logit = self.net(to_tensor(self.prep.transform(X)))
        buy = torch.sigmoid(logit).numpy().ravel()
        return np.column_stack([1 - buy, buy])


def train_mlp(X_train, y_train, X_valid, y_valid, seed=SEED,
              scale=True, epochs=EPOCHS):
    """MLP를 배우고 검증 손실이 가장 낮은 에폭의 가중치로 돌려준다"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    prep = preprocess(X_train.columns, scale=scale).fit(X_train)
    xt, yt = to_tensor(prep.transform(X_train), y_train)
    xv, yv = to_tensor(prep.transform(X_valid), y_valid)
    net = make_net(xt.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(net.parameters(), lr=RATE)
    loader = DataLoader(TensorDataset(xt, yt), batch_size=BATCH,
                        shuffle=True)
    start = time.perf_counter()
    history = [measure(net, loss_fn, xt, yt, xv, yv)]
    best = copy.deepcopy(net.state_dict())
    for _ in range(epochs):
        net.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(net(xb), yb).backward()
            opt.step()
        history.append(measure(net, loss_fn, xt, yt, xv, yv))
        if history[-1][1] == min(h[1] for h in history):
            best = copy.deepcopy(net.state_dict())
    seconds = time.perf_counter() - start
    net.load_state_dict(best)
    return MlpModel(prep, net, history_table(history), seconds)


def history_table(history):
    """[(학습 손실, 검증 손실), ...] → 에폭 0부터 매긴 표"""
    table = pd.DataFrame(history, columns=["학습 손실", "검증 손실"])
    table.insert(0, "에폭", range(len(table)))
    return table
