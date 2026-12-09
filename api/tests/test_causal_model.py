import numpy as np

import causal_model.model as cm


def test_learns_rule_on_holdout():
    x, y = cm.synth(2000, 555)
    acc, rec = cm.recall(cm.pretrained(), x, y)
    assert acc > 0.9, acc
    assert all(r > 0.8 for r in rec), rec


def test_high_confounder_risk_never_direct():
    x, _ = cm.synth(500, 321)
    x[:, 3] = 0.95
    assert (cm.pretrained().probs(x).argmax(1) == 0).sum() < 10


def test_neutral_vector_is_not_direct():
    assert cm.pretrained().probs(np.full((1, cm.D), 0.5, cm.F)).argmax() != 0


def test_rejects_bad_width():
    try:
        cm.matrix([[0.1] * 5])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_weights_roundtrip_in_rust_serde_format():
    m = cm.pretrained()
    back = cm.Model.from_json(m.to_json())
    x, _ = cm.synth(10, 1)
    assert np.array_equal(m.probs(x), back.probs(x))
    assert set(__import__("json").loads(m.to_json())["w1"]) == {"v", "dim", "data"}
