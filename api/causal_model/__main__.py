"""CLI mirroring the Rust binary: python -m causal_model score|train|eval ..."""
import json
import sys

from .model import evaluate, load, score, train


def run(a):
    path = lambda i: a[i] if len(a) > i else "model.json"
    cmd = a[0] if a else "score"
    if cmd == "score":
        s = sys.stdin.read()
        if not s.strip():
            return {"scores": []}
        try:
            req = json.loads(s)
        except ValueError as e:
            raise ValueError(f"invalid request: {e}") from e
        return {"scores": score(load(path(1)), req["candidates"])}
    if cmd == "train":
        if len(a) < 2:
            raise ValueError("usage: train <data.jsonl> [model.json]")
        return train(a[1], path(2))
    if cmd == "eval":
        return evaluate(path(1))
    raise ValueError(f"unknown command {cmd}")


def main():
    try:
        print(json.dumps(run(sys.argv[1:])))
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(2)


if __name__ == "__main__":
    main()
