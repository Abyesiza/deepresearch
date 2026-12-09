import json
import re
from collections import defaultdict
from dataclasses import dataclass

CAUSAL = ("because", "therefore", "causes", "leads to", "results in", "mechanism", "due to", "however", "confound", "limitation", "trade-off")


@dataclass(frozen=True)
class Hit:
    url: str
    title: str = ""
    lang: str = "en"
    region: str = "wt-wt"
    arm: str = ""
    # Sources that already return the content (social posts, abstracts) fill these so the reader skips fetching.
    text: str = ""
    domain: str = ""
    kind: str = ""


@dataclass
class Doc:
    url: str
    domain: str
    kind: str
    text: str
    lang: str = "en"
    region: str = "wt-wt"
    links: tuple = ()
    via: str = ""


@dataclass
class Obs:
    url: str
    domain: str
    hyp: int
    stance: float
    conf: float
    region: str
    feat: tuple


def norm_url(u):
    return u.split("#")[0].rstrip("/")


def causal_score(text):
    t = text.lower()
    return min(1.0, sum(s in t for s in CAUSAL) / 4)


class LLM:
    def __init__(self, fn):
        self.fn = fn

    def json(self, system, prompt, tries=2):
        for _ in range(tries):
            m = re.search(r"\{.*\}", self.fn(system, prompt), re.S)
            try:
                return json.loads(m.group(0))
            except (AttributeError, ValueError):
                prompt += "\nReturn valid JSON only."
        return {}


class EventBus:
    def __init__(self):
        self.subs = defaultdict(list)

    def on(self, event, fn):
        self.subs[event].append(fn)
        return fn

    def emit(self, event, **kw):
        for fn in self.subs[event]:
            fn(**kw)


class Subscriber:
    def attach(self, bus):
        for n in dir(self):
            if n.startswith("on_"):
                bus.on(n[3:], getattr(self, n))
        return self
