"""NumPy port of scorer/src/main.rs (the Rust causal_tensor_model).

Same architecture, initialisation, synthetic data, training loop and
model.json format (ndarray serde layout), so model files are interchangeable.
"""
import json
from pathlib import Path

import numpy as np

D, H, C = 6, 16, 3
LABELS = ("DirectCausal", "Confounded", "NeedsMoreResearch")
F = np.float32
MASK = (1 << 64) - 1


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / np.maximum(e.sum(axis=1, keepdims=True), F(1e-12))


def _arr(a):
    return {"v": 1, "dim": list(a.shape), "data": [float(v) for v in a.ravel()]}


def _unarr(d):
    return np.asarray(d["data"], dtype=F).reshape(d["dim"])


class Model:
    def __init__(self, w1=None, b1=None, w2=None, b2=None):
        r, c = np.indices((H, D))
        self.w1 = w1 if w1 is not None else ((((r * 17 + c * 31) % 29) - 14.0) * 0.04).astype(F)
        self.b1 = b1 if b1 is not None else np.zeros(H, F)
        r, c = np.indices((C, H))
        self.w2 = w2 if w2 is not None else ((((r * 13 + c * 23) % 19) - 9.0) * 0.06).astype(F)
        self.b2 = b2 if b2 is not None else np.zeros(C, F)

    def forward(self, x):
        z1 = x @ self.w1.T + self.b1
        h = np.maximum(z1, 0)
        return z1, h, softmax(h @ self.w2.T + self.b2)

    def probs(self, x):
        return self.forward(x)[2]

    def step(self, x, y, lr):
        n, lr = F(len(x)), F(lr)
        z1, h, d = self.forward(x)
        rows = np.arange(len(y))
        loss = float(-np.log(np.maximum(d[rows, y], F(1e-12))).sum() / n)
        d[rows, y] -= 1
        d /= n
        dz1 = (d @ self.w2) * (z1 > 0)
        self.w2 = self.w2 - d.T @ h * lr
        self.b2 = self.b2 - d.sum(0) * lr
        self.w1 = self.w1 - dz1.T @ x * lr
        self.b1 = self.b1 - dz1.sum(0) * lr
        return loss

    def fit(self, x, y, epochs, lr):
        loss = 0.0
        for _ in range(epochs):
            loss = self.step(x, y, lr)
        return loss

    def to_json(self):
        return json.dumps({k: _arr(getattr(self, k)) for k in ("w1", "b1", "w2", "b2")})

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        return cls(**{k: _unarr(d[k]) for k in ("w1", "b1", "w2", "b2")})


def rule(x):
    if x[3] > 0.6:
        return 1
    if x[4] < 0.3 or x[5] < 0.3:
        return 2
    return 0 if 0.35 * x[0] + 0.2 * x[1] + 0.15 * x[2] + 0.3 * x[4] > 0.5 else 2


def synth(n, seed):
    s, vals = seed, []
    for _ in range(n * D):
        s = (s * 6364136223846793005 + 1442695040888963407) & MASK
        vals.append((s >> 40) / 16777216.0)
    x = np.asarray(vals, dtype=F).reshape(n, D)
    return x, np.array([rule(r) for r in x], dtype=np.int64)


def pretrained():
    x, y = synth(2048, 7)
    m = Model()
    m.fit(x, y, 3000, 0.8)
    return m


def save(m, path):
    Path(path).write_text(m.to_json())


def load(path):
    p = Path(path)
    if p.exists():
        try:
            return Model.from_json(p.read_text())
        except (KeyError, ValueError) as e:
            raise ValueError(f"bad model file: {e}") from e
    m = pretrained()
    p.parent.mkdir(parents=True, exist_ok=True)
    save(m, p)
    return m


def matrix(rows):
    for i, r in enumerate(rows):
        if len(r) != D:
            raise ValueError(f"row {i} has {len(r)} features, expected {D}")
    return np.clip(np.asarray(rows, dtype=F).reshape(len(rows), D), 0, 1)


def recall(m, x, y):
    pred = m.probs(x).argmax(1)
    hit = np.array([((pred == y) & (y == i)).sum() for i in range(C)], dtype=F)
    tot = np.array([(y == i).sum() for i in range(C)], dtype=F)
    return float(hit.sum() / len(y)), (hit / np.maximum(tot, 1)).tolist()


def score(m, rows):
    if not rows:
        return []
    return [
        {"index": i, "p_direct_causal": float(r[0]), "p_confounded": float(r[1]), "p_needs_more_research": float(r[2]), "recommended_action": LABELS[int(r.argmax())]}
        for i, r in enumerate(m.probs(matrix(rows)))
    ]


def train(jsonl, model_path):
    recs = [json.loads(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    if any(r["y"] >= C or r["y"] < 0 for r in recs):
        raise ValueError(f"label out of range, expected 0..{C}")
    x = matrix([r["x"] for r in recs]) if recs else np.zeros((0, D), F)
    y = np.array([r["y"] for r in recs], dtype=np.int64)
    m = load(model_path)
    sx, sy = synth(256, 99)
    x, y = np.concatenate([x, sx]), np.concatenate([y, sy])
    loss = m.fit(x, y, 800, 0.3)
    save(m, model_path)
    return {"trained_on": int(len(y)), "loss": loss}


def evaluate(model_path):
    x, y = synth(2000, 12345)
    acc, rec = recall(load(model_path), x, y)
    return {"accuracy": acc, "recall": rec}
