import numpy as np

from deepresearch.core import Obs
from deepresearch.truth import CopyDetector, TruthDiscovery
from tests.world import build, parse_tags


def observe(docs):
    return [Obs(d.url, d.domain, o["h"], o["stance"], o["conf"], d.region, (0, 0, 0, 0)) for d in docs.values() for o in parse_tags(d.text)]


def solve(docs):
    cd = CopyDetector()
    L = list(docs.values())
    cl = cd.clusters(L)
    from collections import Counter
    c = Counter(cl)
    w = {d.url: 1 / c[i] for d, i in zip(L, cl)}
    return TruthDiscovery().fit(observe(docs), 3, w), cl


def test_copy_detector_groups_mainstream_only():
    docs = build(0)
    _, cl = solve(docs)
    names = list(docs)
    main = {cl[i] for i, u in enumerate(names) if "main" in u}
    others = [cl[i] for i, u in enumerate(names) if "main" not in u]
    assert len(main) == 1
    assert len(set(others)) == len(others) and not main & set(others)


def test_majority_vote_is_wrong_but_posterior_recovers_hidden_truth():
    wins, maj_wrong = 0, 0
    for seed in range(20):
        docs = build(seed)
        votes = sum(np.sign(o.stance) for o in observe(docs) if o.hyp == 2)
        maj_wrong += votes < 0
        post, _ = solve(docs)
        wins += post.p[2] > 0.5 and post.p[0] > 0.9 and post.p[1] < 0.1
    assert maj_wrong == 20
    assert wins >= 18, wins


def test_does_not_blindly_trust_contrarians():
    for seed in range(20):
        post, _ = solve(build(seed, obscure_acc=0.1))
        assert post.p[2] < 0.5, (seed, post.p)


def test_interval_widens_with_less_evidence():
    docs = build(3)
    few = {u: d for u, d in docs.items() if "main" not in u and "ind0" not in u and "ind1" not in u and "ind2" not in u}
    wide, _ = solve(few)
    full, _ = solve(docs)
    assert (wide.hi - wide.lo)[2] > 0.0 and (full.hi - full.lo)[0] <= (wide.hi - wide.lo)[0] + 0.1


def test_leave_one_out_blocks_self_confirmation():
    docs = build(5)
    lone = {u: d for u, d in docs.items() if u.endswith("obscure0.example/note") or "ind0" in u}
    post, _ = solve(lone)
    assert post.theta.max() < 0.98
