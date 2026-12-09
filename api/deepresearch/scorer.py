import json
import subprocess


class RustScorer:
    def __init__(self, binary="scorer/target/release/causal_tensor_model", model="model.json"):
        self.binary, self.model = binary, model

    def run(self, *args, stdin=""):
        p = subprocess.run([self.binary, *args], input=stdin, text=True, capture_output=True)
        out = json.loads(p.stdout or "{}")
        if p.returncode:
            raise RuntimeError(out.get("error", p.stderr))
        return out

    def score(self, feats):
        return self.run("score", self.model, stdin=json.dumps({"candidates": feats}))["scores"] if feats else []

    def train(self, jsonl):
        return self.run("train", jsonl, self.model)


class PyScorer:
    """In-process drop-in for RustScorer backed by the NumPy port in causal_model."""

    def __init__(self, model="model.json"):
        self.model = model

    def score(self, feats):
        import causal_model

        return causal_model.score(causal_model.load(self.model), feats) if feats else []

    def train(self, jsonl):
        import causal_model

        return causal_model.train(jsonl, self.model)
