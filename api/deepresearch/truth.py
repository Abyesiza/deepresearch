import re
from dataclasses import dataclass

import numpy as np


class CopyDetector:
    def __init__(self, k=5, size=128, thr=0.5):
        self.k, self.size, self.thr, self.memo = k, size, thr, {}

    def sketch(self, d):
        if d.url not in self.memo:
            w = re.findall(r"\w+", d.text.lower())
            sh = {hash(" ".join(w[i : i + self.k])) for i in range(max(1, len(w) - self.k + 1))}
            self.memo[d.url] = (set(sorted(sh)[: self.size]), set(re.findall(r"\d[\d.,]{2,}", d.text)), set(d.links))
        return self.memo[d.url]

    def sim(self, a, b):
        u = sorted(a[0] | b[0])[: self.size]
        s = sum(x in a[0] and x in b[0] for x in u) / max(1, len(u))
        exact = [len(x & y) / len(x | y) for x, y, m in ((a[1], b[1], 4), (a[2], b[2], 3)) if len(x) >= m and len(y) >= m]
        return max([s] + exact)

    def clusters(self, docs):
        sk = [self.sketch(d) for d in docs]
        parent = list(range(len(docs)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(docs)):
            for j in range(i):
                if self.sim(sk[i], sk[j]) >= self.thr:
                    parent[find(i)] = find(j)
        return [find(i) for i in range(len(docs))]


@dataclass
class Posterior:
    doms: list
    theta: np.ndarray
    p: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    ess: np.ndarray
    conflict: np.ndarray
    M: np.ndarray
    W: np.ndarray

    def side(self, h, agree, floor=0.2):
        lean = 1 if self.p[h] >= 0.5 else -1
        idx = [i for i in np.argsort(-self.W[:, h]) if self.W[i, h] > floor and (np.sign(self.M[i, h]) == lean) == agree]
        return [(self.doms[i], float(self.theta[i])) for i in idx]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class TruthDiscovery:
    def __init__(self, a0=2.0, b0=1.0, prior=0.5, iters=60, draws=400, seed=0):
        self.a0, self.b0, self.prior, self.iters, self.draws = a0, b0, prior, iters, draws
        self.rng = np.random.default_rng(seed)

    def fit(self, obs, k, weight):
        doms = sorted({o.domain for o in obs})
        ix = {d: i for i, d in enumerate(doms)}
        S = len(doms)
        net, tot = np.zeros((S, k)), np.zeros((S, k))
        for o in obs:
            v = weight[o.url] * o.conf
            net[ix[o.domain], o.hyp] += v * o.stance
            tot[ix[o.domain], o.hyp] += v
        M = net / np.maximum(tot, 1e-9)
        W = np.minimum(1.0, tot)
        E = M * W
        a, b = np.full(S, self.a0), np.full(S, self.b0)
        pl = np.log(self.prior / (1 - self.prior))
        for _ in range(self.iters):
            th = np.clip(a / (a + b), 0.02, 0.98)
            L = np.log(th / (1 - th))
            z = pl + (E * L[:, None]).sum(0)
            pm = sigmoid(z[None, :] - E * L[:, None])
            ok = W * (pm * (1 + M) / 2 + (1 - pm) * (1 - M) / 2)
            na, nb = self.a0 + ok.sum(1), self.b0 + (W - ok).sum(1)
            done = np.abs(na - a).max() + np.abs(nb - b).max() < 1e-7
            a, b = na, nb
            if done:
                break
        th = np.clip(a / (a + b), 0.02, 0.98)
        p = sigmoid(pl + (E * np.log(th / (1 - th))[:, None]).sum(0))
        d = np.clip(self.rng.beta(a[:, None], b[:, None], size=(S, self.draws)), 1e-3, 1 - 1e-3)
        lo, hi = np.percentile(sigmoid(pl + np.einsum("sk,sn->nk", E, np.log(d / (1 - d)))), [5, 95], axis=0)
        ess = W.sum(0) ** 2 / np.maximum((W**2).sum(0), 1e-9)
        conflict = 1 - np.abs(E.sum(0)) / np.maximum(np.abs(E).sum(0), 1e-9)
        return Posterior(doms, th, p, lo, hi, ess, conflict, M, W)
