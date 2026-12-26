"""Grouped, patient-disjoint training and batch inference."""

import json
import numpy as np
import torch
from torch import nn
from benchmark import metrics, xgb
from cohort import DATA, FEATURES, HORIZONS
from db import start, connect
from psycopg.types.json import Jsonb

torch.set_num_threads(3)


class Encoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.sequence = getattr(nn, kind)(20, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 9))

    def forward(self, x):
        return self.head(self.sequence(x)[0][:, -1])


def train():
    d = np.load(DATA / "windows.npz")
    x, y, g = d["X"], d["Y"], d["groups"]
    unique = np.random.default_rng(19).permutation(np.unique(g))
    tr = np.isin(g, unique[: int(len(unique) * 0.8)])
    test = ~tr
    assert not set(g[tr]) & set(g[test])
    mean = np.nanmean(x[tr], axis=(0, 1))
    std = np.nanstd(x[tr], axis=(0, 1))
    norm = np.nan_to_num((x - mean) / np.maximum(std, 0.001)).clip(-5, 5)
    inputs = torch.from_numpy(np.concatenate([norm, np.isfinite(x)], axis=2))
    labels = torch.from_numpy(y)
    names = (
        [f"Event {j}h" for j in HORIZONS]
        + [f"ICU {j}h" for j in HORIZONS]
        + ["ICU >7 days"]
    )
    scores = {}

    def evaluate(key, p):
        scores[key] = [metrics(y[test, i], p[test, i]) for i in range(9)]

    baseline = []
    flat = x.reshape(len(x), -1)
    for i in range(9):
        booster = xgb.train(
            dict(objective="binary:logistic", max_depth=3, eta=0.09, nthread=3),
            xgb.DMatrix(flat[tr], label=y[tr, i]),
            48,
        )
        booster.save_model(DATA / f"base{i}.ubj")
        baseline.append(booster.inplace_predict(flat))
    evaluate("XGBoost", np.stack(baseline, axis=1))
    nets = []
    for seed, kind in enumerate(["GRU", "LSTM", "GRU", "LSTM"]):
        torch.manual_seed(seed)
        net = Encoder(kind)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        ids = torch.from_numpy(np.where(tr)[0])
        for epoch in range(14):
            for ix in ids[torch.randperm(len(ids))].split(192):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(inputs[ix]), labels[ix]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        nets.append(net.eval())
        torch.save(net.state_dict(), DATA / f"{kind}{seed}.pt")
    np.savez(DATA / "scale.npz", mean=mean, std=std)

    @torch.no_grad()
    def infer(z):
        return np.stack([torch.sigmoid(n(z)).numpy() for n in nets])

    pred = infer(inputs)
    evaluate("GRU", pred[::2].mean(0))
    evaluate("LSTM", pred[1::2].mean(0))
    avg = pred.mean(0)
    evaluate("Ensemble", avg)
    report = dict(
        names=names,
        scores=scores,
        train=int(tr.sum()),
        test=int(test.sum()),
        patients=len(unique),
        held=len(set(g[test])),
        benchmark=json.loads((DATA / "benchmark.json").read_text()),
    )
    (DATA / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["scores"]["Ensemble"], flush=True)
    # Only the evaluation partition is exposed for replay.
    ix = np.where(test)[0]
    effects = []
    for i in range(10):
        z = inputs[ix].clone()
        z[:, :, i] = 0
        effects.append(avg[ix, :4] - infer(z).mean(0)[:, :4])
    effects = np.stack(effects, axis=-1)
    meta, people = json.loads((DATA / "meta.json").read_text())
    records = {}
    for j, i in enumerate(ix):
        key, h = meta[i]
        p = people[key]
        rec = records.setdefault(key, dict(unit=p["unit"], age=p["age"], frames=[]))
        obs = [
            [round(float(v), 2) if np.isfinite(v) else None for v in r[:9]]
            for r in x[i]
        ]
        events = sorted([e for e in p["events"] if e[0] <= h * 60], reverse=True)
        rec["frames"].append(
            dict(
                hour=h,
                obs=obs,
                context={
                    k: list(dict.fromkeys(e[2] for e in events if e[1] == k))[:6]
                    for k in ["Diagnosis", "Medication order", "History"]
                },
                risk=avg[i].round(5).tolist(),
                low=pred[:, i].min(0).tolist(),
                high=pred[:, i].max(0).tolist(),
                effects=effects[j].round(5).tolist(),
            )
        )
    start()
    with connect() as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS cg_stay (id int PRIMARY KEY, body jsonb NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS cg_run (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, created timestamptz DEFAULT now(), body jsonb NOT NULL)"
        )
        db.execute("TRUNCATE cg_stay")
        with db.cursor() as c:
            c.executemany(
                "INSERT INTO cg_stay VALUES (%s,%s)",
                [(int(k), Jsonb(v)) for k, v in records.items()],
            )
    print("Published", len(records), "stays")


if __name__ == "__main__":
    train()
