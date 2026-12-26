"""Run hypothetical changes in memory without writing to historical records."""

from functools import lru_cache
from train import Encoder, DATA, torch, np


@lru_cache(maxsize=1)
def load():
    nets = []
    for i, kind in enumerate(["GRU", "LSTM", "GRU", "LSTM"]):
        model = Encoder(kind)
        model.load_state_dict(
            torch.load(DATA / f"{kind}{i}.pt", map_location="cpu", weights_only=True)
        )
        nets.append(model.eval())
    with np.load(DATA / "scale.npz") as scale:
        return nets, scale["mean"], scale["std"]


@torch.inference_mode()
def score(frame, age, edits):
    nets, mean, std = load()
    x = np.array([r + [age] for r in frame["obs"]], dtype="f")
    for i, v in enumerate(edits):
        if v is not None:
            x[-1, i] = v
    norm = np.nan_to_num((x - mean) / np.maximum(std, 0.001)).clip(-5, 5)
    z = torch.from_numpy(np.concatenate([norm, np.isfinite(x)], axis=1)[None])
    pred = np.stack([torch.sigmoid(net(z))[0].numpy() for net in nets])
    return dict(
        risk=pred.mean(0).tolist(), low=pred.min(0).tolist(), high=pred.max(0).tolist()
    )
