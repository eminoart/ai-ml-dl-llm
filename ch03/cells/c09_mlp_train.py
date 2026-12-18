import copy
import time
from review_kit import MlpModel, history_table, measure

start = time.perf_counter()
history = [measure(net, loss_fn, xt, yt, xv, yv)]  # 0에폭: 배우기 전
best_state = copy.deepcopy(net.state_dict())
for epoch in range(1, 51):  # 학습 세트를 50바퀴 돈다
    net.train()
    for xb, yb in loader:  # 64건마다 한 번씩 고친다
        opt.zero_grad()  # 지난번 고칠 방향을 지운다
        loss_fn(net(xb), yb).backward()  # 손실을 줄일 방향 계산
        opt.step()  # 그 방향으로 가중치를 조금 옮긴다
    history.append(measure(net, loss_fn, xt, yt, xv, yv))
    if history[-1][1] == min(h[1] for h in history):
        best_state = copy.deepcopy(net.state_dict())  # 검증 손실 최저
net.load_state_dict(best_state)
mlp = MlpModel(prep, net, history_table(history),
               time.perf_counter() - start)
shown = mlp.history.iloc[[0, 1, 5, 10, 20, 30, 40, 50]]
print(shown.round(4).to_string(index=False))
print("검증 손실이 가장 낮은 에폭:", mlp.best_epoch)
