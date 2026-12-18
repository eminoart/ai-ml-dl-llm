"""7장 사전학습 언어 모델: 불러오기·조각 나누기·미세 조정·예측·카드 점검

Hugging Face transformers에서는 AutoTokenizer와
AutoModelForSequenceClassification만 쓰고, 학습 반복은 3장 train_mlp처럼
직접 짠다(Trainer를 쓰지 않음). 모델은 커밋 해시(revision)로 고정한다.
같은 seed·같은 버전·같은 CPU면 같은 숫자가 나온다(GPU는 끝자리가 다를 수
있다)
"""
import copy
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .cnn import device_label, pick_device
from .mlp import history_table

BATCH = 16  # 한 번 고칠 때 보는 리뷰 수
EVAL_BATCH = 64  # 예측할 때 한 번에 넣는 리뷰 수
MAX_LEN = 128  # 조각 수 상한(이보다 긴 리뷰는 뒤를 자른다)
LOG_EVERY = 50  # 학습 곡선: 이만큼 고칠 때마다 평균 학습 손실을 적는다
# 모델 카드에서 뽑아 볼 줄: 라이선스·기반 모델·데이터 출처·지문·나누기
CARD_PATTERN = re.compile(r"^license:|^base_model:|Source:|SHA-256|"
                          r"[0-9a-f]{64}|train /", re.IGNORECASE)


def load_plm(name, revision, labels=2, seed=config.SEED):
    """조각 나누개(토크나이저)와 분류 모델을 커밋 해시로 불러온다

    labels개짜리 분류 머리를 새로 붙인다(seed로 초기화). labels=None이면
    모델에 이미 있는 분류 머리를 그대로 쓴다(공개 미세 조정 모델)
    """
    # .bin만 있는 커밋에서 transformers가 고정 커밋 밖의 변환본
    # (model.safetensors)을 따로 더 받지 않게 한다
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer)

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    options = {} if labels is None else {"num_labels": labels}
    if name in config.BIN_ONLY:
        options["use_safetensors"] = False
    torch.manual_seed(seed)  # 새 분류 머리의 처음 값
    model = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision, **options)
    return tok, model


def count_params(model):
    """모델의 숫자(가중치) 개수"""
    return sum(p.numel() for p in model.parameters())


def encode(texts, tok, max_len=MAX_LEN):
    """리뷰 묶음 → 조각 번호 텐서. 묶음 안 가장 긴 리뷰에 맞춰 채운다"""
    return tok(list(texts), truncation=True, max_length=max_len,
               padding=True, return_tensors="pt")


def piece_counts(texts, tok):
    """리뷰마다 조각 수(맨 앞·뒤 특수 조각 포함, 자르지 않고 센다)"""
    ids = tok(list(texts), truncation=False)["input_ids"]
    return np.array([len(row) for row in ids])


def logits_of(model, tok, texts, max_len=MAX_LEN, batch=EVAL_BATCH):
    """리뷰마다 두 갈래 점수(로짓). 배우지 않는다

    길이가 비슷한 리뷰끼리 묶어 빈칸 채우기를 줄이고, 원래 순서로 되돌린다
    """
    import torch

    texts = list(texts)
    order = np.argsort([len(text) for text in texts], kind="stable")
    device = next(model.parameters()).device
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            rows = order[start:start + batch]
            enc = encode([texts[i] for i in rows], tok, max_len)
            parts.append(model(**enc.to(device)).logits.float().cpu())
    logits = torch.cat(parts)
    back = torch.empty_like(logits)
    back[torch.as_tensor(order)] = logits
    return back


def plm_proba(model, tok, texts, max_len=MAX_LEN):
    """리뷰마다 갈래별 확률(행: 리뷰, 열: 갈래 번호)"""
    import torch

    return torch.softmax(logits_of(model, tok, texts, max_len),
                         dim=1).numpy()


def valid_check(model, tok, texts, labels, max_len):
    """검증 손실과 불만 확률(가장 좋은 에폭의 확률을 남기려고 같이 잰다)"""
    import torch
    from torch import nn

    logits = logits_of(model, tok, texts, max_len)
    loss = nn.functional.cross_entropy(logits, torch.as_tensor(labels))
    return loss.item(), torch.softmax(logits, dim=1)[:, 1].numpy()


def fine_tune(model, tok, train, valid, rate, epochs=None,
              seed=config.SEED, batch=BATCH, max_len=MAX_LEN,
              device=None, log_every=LOG_EVERY):
    """사전학습 모델 전체를 리뷰로 조금 더 배운다(미세 조정)

    train·valid는 text·label 칸이 있는 표. 에폭마다 검증 손실을 재고
    가장 낮은 에폭의 가중치로 되돌린다. 돌려주는 것: 손실 표(에폭),
    학습 곡선(log_every번 고칠 때마다 평균 학습 손실), 학습 초(검증
    재는 시간 빼고), 가장 좋은 에폭의 검증 불만 확률
    """
    import torch

    device = device or pick_device()
    epochs = epochs or config.FT_EPOCHS
    model.to(device)
    torch.manual_seed(seed)  # 드롭아웃
    shuffle = np.random.default_rng(seed)  # 에폭마다 섞는 순서
    texts = train["text"].tolist()
    y = torch.as_tensor(train["label"].to_numpy())
    y_valid = valid["label"].to_numpy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    loss, proba = valid_check(model, tok, valid["text"], y_valid, max_len)
    history, curve, seconds = [(np.nan, loss)], [], 0.0
    best = (loss, copy.deepcopy(model.state_dict()), proba)
    for _ in range(epochs):
        model.train()
        losses, start = [], time.perf_counter()
        rows = shuffle.permutation(len(texts))
        for begin in range(0, len(texts), batch):
            pick = rows[begin:begin + batch]
            enc = encode([texts[i] for i in pick], tok, max_len)
            out = model(**enc.to(device), labels=y[pick].to(device))
            optimizer.zero_grad()
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())
            if len(losses) % log_every == 0:
                done = (len(curve) + 1) * log_every
                curve.append((done, np.mean(losses[-log_every:])))
        seconds += time.perf_counter() - start
        loss, proba = valid_check(model, tok, valid["text"], y_valid,
                                  max_len)
        history.append((float(np.mean(losses)), loss))
        if loss < best[0]:
            best = (loss, copy.deepcopy(model.state_dict()), proba)
    model.load_state_dict(best[1])
    steps = pd.DataFrame(curve, columns=["고친 횟수", "학습 손실"])
    return history_table(history), steps, seconds, best[2]


class FtRun:
    """미세 조정 한 번의 결과(가중치는 넣지 않는다)

    settings: 모델·커밋·seed·학습률 등, history: 에폭별 손실,
    steps: 학습 곡선, seconds: 학습 초, predict_seconds: 테스트 예측 초,
    valid·test: row(파일 줄 번호)·proba(불만 확률) 표,
    probes: 책이 만든 예문(config.PROBE_TEXTS)마다 불만 확률
    """

    def __init__(self, settings, history, steps, seconds,
                 predict_seconds, valid, test, probes):
        self.settings, self.history, self.steps = settings, history, steps
        self.seconds, self.predict_seconds = seconds, predict_seconds
        self.valid, self.test, self.probes = valid, test, probes
        best = history["검증 손실"].idxmin()
        self.best_epoch = int(history.loc[best, "에폭"])


def fine_tune_run(spec, train, valid, test, seed, rate, epochs=None):
    """모델 불러오기 → 미세 조정 → 테스트 예측까지 한 번에(FtRun)

    spec은 (모델 이름, 커밋 해시). train·valid·test는 row·text·label 표
    """
    device = pick_device()
    tok, model = load_plm(*spec, seed=seed)
    history, steps, seconds, valid_proba = fine_tune(
        model, tok, train, valid, rate, epochs, seed, device=device)
    start = time.perf_counter()
    test_proba = plm_proba(model, tok, test["text"])[:, 1]
    predict_seconds = time.perf_counter() - start
    probe = plm_proba(model, tok, config.PROBE_TEXTS)[:, 1]
    probes = {text: round(float(p), 4)
              for text, p in zip(config.PROBE_TEXTS, probe)}
    settings = {"model": spec[0], "revision": spec[1], "seed": seed,
                "rate": rate, "rows": len(train),
                "epochs": int(history["에폭"].max()), "batch": BATCH,
                "max_len": MAX_LEN, "params": count_params(model),
                "device": device_label(device)}
    return FtRun(settings, history, steps, seconds, predict_seconds,
                 proba_table(valid, valid_proba),
                 proba_table(test, test_proba), probes)


def proba_table(rows, proba):
    """row(파일 줄 번호)와 불만 확률(소수 넷째 자리)"""
    return pd.DataFrame({"row": rows["row"].to_numpy(),
                         "proba": np.round(proba.astype(float), 4)})


def plain(table):
    """표 → JSON에 적을 칸별 목록(소수 넷째 자리, 빈 값은 null)"""
    table = table.round(4).astype(object)
    return table.where(table.notna(), None).to_dict("list")


def run_folder():
    return config.SAVED_DIR / "ch07-ft"


def save_run(run, name):
    """확률·손실·설정을 saved/ch07-ft/에 저장한다(가중치는 넣지 않음)"""
    folder = run_folder()
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"settings": run.settings, "seconds": round(run.seconds, 1),
            "predict_seconds": round(run.predict_seconds, 1),
            "probes": run.probes,
            "history": plain(run.history), "steps": plain(run.steps)}
    (folder / f"{name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    both = pd.concat([run.valid.assign(part="valid"),
                      run.test.assign(part="test")])
    both.to_csv(folder / f"{name}.csv.gz", index=False,
                compression={"method": "gzip", "mtime": 0})
    return folder / f"{name}.json"


def load_run(name):
    """save_run으로 저장한 결과를 읽는다(다시 배우지 않음)"""
    folder = run_folder()
    meta = json.loads((folder / f"{name}.json").read_text("utf-8"))
    both = pd.read_csv(folder / f"{name}.csv.gz")
    parts = [both.loc[both["part"] == p, ["row", "proba"]]
             .reset_index(drop=True) for p in ("valid", "test")]
    return FtRun(meta["settings"], pd.DataFrame(meta["history"]),
                 pd.DataFrame(meta["steps"]), meta["seconds"],
                 meta["predict_seconds"], *parts, meta["probes"])


def run_or_saved(name, use_saved, *args, **kwargs):
    """use_saved면 저장한 결과를 읽고, 아니면 미세 조정한 뒤 저장한다"""
    if use_saved:
        print(f"저장본을 읽었습니다(시간은 저장 당시 값): "
              f"saved/ch07-ft/{name}.json")
        return load_run(name)
    run = fine_tune_run(*args, **kwargs)
    save_run(run, name)
    return run


def star_proba(model, tok, texts):
    """별점 네 갈래 모델의 불만 확률 = P(1점) + P(2점)"""
    proba = plm_proba(model, tok, texts)
    names = [model.config.id2label[i] for i in range(proba.shape[1])]
    low = [names.index(str(star)) for star in config.COMPLAINT_STARS]
    return proba[:, low].sum(axis=1)


def card_lines(text):
    """카드 글에서 데이터·라이선스·나누기 줄(행 번호, 줄)"""
    return [(no, line.strip())
            for no, line in enumerate(text.splitlines(), 1)
            if CARD_PATTERN.search(line)]


def card_check(name, revision, sha=None, width=60):
    """모델 카드(README.md)에서 학습 데이터·라이선스 줄을 뽑아 보인다

    sha(우리 리뷰 파일 지문)를 주면 카드에 같은 값이 있는지 알린다
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(name, "README.md", revision=revision)
    text = Path(path).read_text(encoding="utf-8")
    lines = card_lines(text)
    print(f"모델 카드 {name}@{revision[:7]}에서 찾은 줄:")
    for no, line in lines:
        short = line if len(line) <= width else line[:width - 1] + "…"
        print(f"  {no}행: {short}")
    same = sha is not None and sha in text
    if sha is not None:
        print(f"우리 리뷰 파일 지문 {sha[:12]}…이 카드에 "
              + ("있음: 같은 파일로 학습했다고 밝힌 모델" if same
                 else "없음"))
    return {"lines": lines, "same_sha": same}
