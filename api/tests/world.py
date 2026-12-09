import json
import random
import re

from deepresearch.core import Doc, Hit
from deepresearch.engine import FOLLOW, JUDGE, PLAN, TRANSLATE, WIDEN
from deepresearch.sources import Source

TRUTH = [1, -1, 1]
HYPS = ["A causes B via mechanism M", "A is unrelated to B", "Hidden factor C drives B"]
WORDS = [f"w{i}" for i in range(3000)]
REGIONS = ["us-en", "fr-fr", "de-de", "cn-zh", "xa-ar", "in-en", "br-pt", "jp-jp", "ru-ru", "za-en"]


def body(rng, tags):
    t = " ".join(rng.choice(WORDS) for _ in range(120))
    return f"{t} because therefore mechanism however 2019 4821 3377 9150 " + " ".join(f"[[{h}:{s:+.1f}]]" for h, s in tags)


def noisy(rng, acc, hs=(0, 1)):
    return [(h, TRUTH[h] * 0.9 * (1 if rng.random() < acc else -1)) for h in hs]


def build(seed, obscure_acc=0.95, n_copies=14):
    rng = random.Random(seed)
    docs = {}
    for i in range(10):
        u = f"https://ind{i}.example/p"
        docs[u] = Doc(u, f"ind{i}.example", "html", body(rng, noisy(rng, 0.85)), "en", REGIONS[i % 10], ())
    origin = body(rng, [(0, 0.9), (1, -0.9), (2, -0.9)])
    for i in range(n_copies + 1):
        u = f"https://main{i}.example/story"
        docs[u] = Doc(u, f"main{i}.example", "html", origin + f" extra{i}" if i else origin, "en", "us-en", ())
    for i, r in enumerate(["cn-zh", "xa-ar", "za-en"]):
        u = f"https://obscure{i}.example/note"
        docs[u] = Doc(u, f"obscure{i}.example", "html", body(rng, noisy(rng, obscure_acc) + [(2, 0.9)]), "xx", r, ())
    return docs


def parse_tags(text):
    return [{"h": int(h), "stance": float(s), "conf": 0.9, "temporal": 0.7, "counterfactual": 0.5, "confounder": 0.2} for h, s in re.findall(r"\[\[(\d):([+-][\d.]+)\]\]", text)]


def fake_llm(system, prompt):
    if system == PLAN:
        return json.dumps({"hypotheses": HYPS, "queries": ["A B causal", "A B limitations", "A B primary data"]})
    if system == JUDGE:
        return json.dumps({"obs": parse_tags(json.loads(prompt)["text"])})
    if system == TRANSLATE:
        d = json.loads(prompt)
        return json.dumps({"t": [f"[{d['lang']}] {q}" for q in d["queries"]]})
    if system == FOLLOW:
        return json.dumps({"queries": ["A B independent replication"]})
    if system == WIDEN:
        return json.dumps({"queries": ["A B controlled trial", "A B longitudinal data"]})
    return "{}"


class FakeSource(Source):
    name = "ddg"

    def __init__(self, docs):
        self.docs = docs

    def search(self, query, lang, region, n):
        rng = random.Random(hash((query, lang, region)) & 0xFFFFFF)
        return [(u, "") for u in rng.sample(list(self.docs), min(n, len(self.docs)))]


class FakeReader:
    def __init__(self, docs):
        self.docs = docs

    def read(self, hit):
        return self.docs.get(hit.url)
