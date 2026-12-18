"""4장 딥러닝: 작은 CNN과 사전학습 모델(ResNet-18)의 특징 벡터

학습 반복은 3장 train_mlp와 같은 꼴이다(검증 손실이 가장 낮은 에폭의
가중치를 쓴다). 같은 seed·같은 버전·같은 CPU 환경이면 같은 숫자가 나온다
"""
import copy
import time

import numpy as np
import pandas as pd

from . import config
from .config import SEED
from .mlp import history_table

EPOCHS = 20  # 학습 세트를 처음부터 끝까지 도는 횟수의 최대
BATCH = 128  # 한 번 고칠 때 보는 맵 수
RATE = 0.001  # Adam 학습률
EVAL_BATCH = 2048  # 손실·예측을 잴 때 한 번에 넣는 맵 수(메모리 때문)
EMBED_SIZE = 64  # 사전학습 모델에 넣을 크기(가로·세로)
# ImageNet 사진의 채널별 평균·표준편차(사전학습 때 쓴 값)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device():
    """GPU가 있으면 cuda, 없으면 cpu"""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def device_label(device):
    """시간 칸에 적을 장치 이름: CPU, 또는 GPU 이름 끝말(Tesla T4 → T4)"""
    import torch

    if str(device).startswith("cuda"):
        return torch.cuda.get_device_name(0).split()[-1]
    return "CPU"


def to_images(maps):
    """맵(0·1·2) → 0·0.5·1 float32 텐서, 모양 (장 수, 1, 세로, 가로)"""
    import torch

    images = np.asarray(maps, dtype=np.float32) / 2
    return torch.from_numpy(images[:, None])


def make_cnn(classes=9, size=32):
    """합성곱 두 번(16·32칸) → 선형 층 64칸 → 패턴 9개 점수"""
    from torch import nn

    side = size // 4  # 풀링을 두 번 하면 가로·세로가 1/4
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * side * side, 64), nn.ReLU(),
        nn.Linear(64, classes))


def class_weights(y, classes=9):
    """패턴 수에 반비례하는 무게(scikit-learn의 'balanced'와 같은 식)"""
    counts = np.bincount(y, minlength=classes)
    return len(y) / (classes * np.maximum(counts, 1))


def scores_of(net, images, device, batch=EVAL_BATCH):
    """맵 묶음마다 점수(로짓)를 재서 이어 붙인다(배우지 않음)"""
    import torch

    net.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            part = images[start:start + batch].to(device)
            outputs.append(net(part).cpu())
    return torch.cat(outputs)


def measure(net, loss_fn, sets, device):
    """(학습 손실, 검증 손실). sets는 ((맵, 정답), (맵, 정답))"""
    return tuple(loss_fn(scores_of(net, x, device), y).item()
                 for x, y in sets)


def augment_batch(xb, generator):
    """맵마다 0·90·180·270도 중 하나로 돌리고 절반은 좌우로 뒤집는다

    90도 단위라 칸 값이 섞이지 않는다(보간 없음)
    """
    import torch

    turns = torch.randint(0, 4, (len(xb),), generator=generator)
    out = xb.clone()
    for k in (1, 2, 3):
        chosen = turns == k
        out[chosen] = torch.rot90(xb[chosen], k, dims=(2, 3))
    flip = torch.rand(len(xb), generator=generator) < 0.5
    out[flip] = out[flip].flip(3)
    return out


class CnnModel:
    """학습한 CNN. predict는 맵마다 패턴 번호를 돌려준다"""

    def __init__(self, net, history, seconds, device, settings):
        self.net, self.history = net, history
        self.seconds, self.device = seconds, device  # 학습 초·장치
        self.settings = settings  # seed·무게·증강·학습한 장치 이름
        best = history["검증 손실"].idxmin()
        self.best_epoch = int(history.loc[best, "에폭"])

    def predict(self, maps):
        scores = scores_of(self.net, to_images(maps), self.device)
        return scores.argmax(dim=1).numpy()


def train_cnn(maps_train, y_train, maps_valid, y_valid, seed=SEED,
              weight=None, augment=False, epochs=None, device=None):
    """작은 CNN을 배우고 검증 손실이 가장 낮은 에폭의 가중치로 돌려준다

    weight: 패턴마다 손실 무게(None이면 모두 1), augment: 돌리기·뒤집기
    """
    import torch
    from torch import nn

    device = device or pick_device()
    epochs = epochs or EPOCHS
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    xt, yt = to_images(maps_train), torch.as_tensor(y_train)
    xv, yv = to_images(maps_valid), torch.as_tensor(y_valid)
    net = make_cnn(size=xt.shape[-1]).to(device)
    w = None if weight is None else torch.tensor(weight,
                                                 dtype=torch.float32)
    loss_cpu = nn.CrossEntropyLoss(weight=w)  # 손실 재기(CPU)
    loss_fn = nn.CrossEntropyLoss(
        weight=None if w is None else w.to(device))
    opt = torch.optim.Adam(net.parameters(), lr=RATE)
    sets = ((xt, yt), (xv, yv))
    start = time.perf_counter()
    history = [measure(net, loss_cpu, sets, device)]
    best = copy.deepcopy(net.state_dict())
    for _ in range(epochs):
        net.train()
        # 텐서가 이미 메모리에 있어 직접 섞어 자른다(DataLoader와 같은 일)
        order = torch.randperm(len(xt), generator=generator)
        for i in range(0, len(xt), BATCH):
            rows = order[i:i + BATCH]
            xb = xt[rows]
            if augment:
                xb = augment_batch(xb, generator)
            opt.zero_grad()
            loss_fn(net(xb.to(device)), yt[rows].to(device)).backward()
            opt.step()
        history.append(measure(net, loss_cpu, sets, device))
        if history[-1][1] == min(h[1] for h in history):
            best = copy.deepcopy(net.state_dict())
    seconds = time.perf_counter() - start
    net.load_state_dict(best)
    settings = {"seed": seed, "weight": weight is not None,
                "augment": augment, "epochs": epochs,
                "trained_on": device_label(device)}
    return CnnModel(net, history_table(history), seconds, device,
                    settings)


def saved_path(name):
    return config.SAVED_DIR / "ch04-cnn" / f"{name}.pt"


def save_cnn(model, name):
    """가중치·손실 표·학습 시간을 saved/ch04-cnn/에 저장한다"""
    import torch

    path = saved_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.net.state_dict().items()}
    torch.save({"state": state, "history": model.history.to_dict("list"),
                "seconds": model.seconds, "settings": model.settings},
               path)
    return path


def load_cnn(name, device=None):
    """save_cnn으로 저장한 CNN을 읽는다(다시 배우지 않음)"""
    import torch

    device = device or pick_device()
    saved = torch.load(saved_path(name), map_location="cpu")
    net = make_cnn(size=32)
    net.load_state_dict(saved["state"])
    return CnnModel(net.to(device), pd.DataFrame(saved["history"]),
                    saved["seconds"], device, saved["settings"])


def cnn_or_saved(name, use_saved, *args, **kwargs):
    """use_saved면 저장한 CNN을 읽고, 아니면 배운 뒤 저장한다"""
    if use_saved:
        print(f"저장본을 읽었습니다(학습 시간은 저장 당시 값): "
              f"saved/ch04-cnn/{name}.pt")
        return load_cnn(name)
    model = train_cnn(*args, **kwargs)
    save_cnn(model, name)
    return model


def load_resnet(device=None):
    """ImageNet으로 사전학습한 ResNet-18에서 마지막 분류 층을 뺀 것

    마지막 층 대신 그대로 넘기는 층(Identity)을 두면 512칸 특징 벡터가 나온다
    """
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    return net.eval().to(device or pick_device())


def resnet_input(images, size=EMBED_SIZE):
    """1채널 0~1 맵 → 세 채널, size×size, ImageNet 평균·표준편차로 맞춤"""
    import torch
    from torch.nn import functional

    images = functional.interpolate(images, size=(size, size),
                                    mode="nearest")
    images = images.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def embed(maps, net=None, size=EMBED_SIZE, batch=256, device=None):
    """맵마다 사전학습 모델의 특징 벡터(512칸)를 뽑는다"""
    import torch

    device = device or pick_device()
    net = net or load_resnet(device)
    images = to_images(maps)
    parts = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            part = resnet_input(images[start:start + batch], size)
            parts.append(net(part.to(device)).cpu().numpy())
    return np.vstack(parts)
