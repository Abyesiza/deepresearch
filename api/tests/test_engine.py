import json
import os

from deepresearch.core import EventBus, LLM, Subscriber
from deepresearch.engine import Bandit, Config, DeepResearch, TrainRecorder
from deepresearch.reader import Reader
from deepresearch.scorer import PyScorer, RustScorer
from tests.world import FakeReader, FakeSource, build, fake_llm

BIN = os.path.join(os.path.dirname(__file__), "..", "scorer", "target", "release", "causal_tensor_model" + (".exe" if os.name == "nt" else ""))


def scorer(path):
    return RustScorer(BIN, path) if os.path.exists(BIN) else PyScorer(path)


class Spy(Subscriber):
    def __init__(self):
        self.events = []

    def on_plan(self, hyps, queries):
        self.events.append("plan")

    def on_round(self, n, docs, p, lo, hi, arms):
        self.events.append(("round", n, docs))

    def on_done(self, report):
        self.events.append("done")


def make(tmp_path, seed=1, **kw):
    docs = build(seed)
    bus = EventBus()
    spy = Spy().attach(bus)
    TrainRecorder(str(tmp_path / "train.jsonl")).attach(bus)
    eng = DeepResearch([FakeSource(docs)], FakeReader(docs), fake_llm, langs=("en", "fr", "zh", "ar"), extra_regions=("in-en", "za-en"), scorer=scorer(str(tmp_path / "m.json")), bus=bus, cfg=Config(max_rounds=8, **kw))
    return eng, spy, docs


def test_end_to_end_recovers_hidden_truth_with_events(tmp_path):
    eng, spy, docs = make(tmp_path)
    rep = eng.run("does A cause B")
    assert spy.events[0] == "plan" and spy.events[-1] == "done"
    assert sum(e[0] == "round" for e in spy.events if isinstance(e, tuple)) >= 2
    byh = {r["hypothesis"][:8]: r for r in rep}
    assert rep[0]["verdict"] == "supported" and rep[1]["verdict"] == "refuted"
    assert rep[2]["p_true"] > 0.5
    assert rep[2]["independent_clusters"] >= 3
    assert {"cn-zh", "xa-ar", "za-en"} & set(rep[2]["regions"])
    assert all(r["causal_label"] in ("DirectCausal", "Confounded", "NeedsMoreResearch") for r in rep)
    assert (tmp_path / "train.jsonl").read_text().strip()


def test_corpus_coverage_grows_across_rounds(tmp_path):
    eng, spy, docs = make(tmp_path, arms_per_round=2, queries_per_round=1, hits_per_query=3, patience=99)
    eng.run("x")
    sizes = [e[2] for e in spy.events if isinstance(e, tuple)]
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]
    assert len(eng.docs) >= 0.7 * len(docs)


def test_doc_budget_is_respected(tmp_path):
    eng, _, _ = make(tmp_path, max_docs=12)
    eng.run("x")
    assert len(eng.seen) <= 12


def test_trained_weights_load_back_from_recorded_data(tmp_path):
    eng, _, _ = make(tmp_path)
    eng.run("x")
    r = eng.scorer.train(str(tmp_path / "train.jsonl"))
    assert r["trained_on"] > 256


def test_bandit_tries_every_arm_before_repeating():
    b = Bandit(list("abcdef"))
    first = set()
    for _ in range(2):
        for k in b.pick(3):
            first.add(k)
            b.update(k, 0.0)
    assert first == set("abcdef")


def test_bandit_prefers_productive_arm():
    b = Bandit(list("abc"), c=0.1)
    for _ in range(30):
        for k in "abc":
            b.update(k, 1.0 if k == "b" else 0.0)
    assert b.pick(1) == ["b"]


def test_llm_json_survives_prose_and_fences():
    for raw in ('Sure!\n```json\n{"a": 1}\n```\nHope that helps', '{"a": 1}'):
        assert LLM(lambda s, p: raw).json("s", "p") == {"a": 1}
    assert LLM(lambda s, p: "no json here").json("s", "p") == {}


def test_reader_blocks_private_and_non_http(tmp_path):
    r = Reader(cache=str(tmp_path))
    for u in ("http://127.0.0.1/x", "http://169.254.169.254/latest", "http://10.0.0.5/", "file:///etc/passwd", "ftp://x.com/a", "https://www.facebook.com/p"):
        assert not r.safe(u), u


def test_reader_parses_html_and_pdf(tmp_path):
    import pymupdf
    r = Reader(cache=str(tmp_path))
    kind, text, links = r.parse(b"<html><body><article><p>" + b"Rainfall causes flooding because soil saturates. " * 20 + b'</p><a href="https://other.org/x">l</a></article></body></html>', "text/html")
    assert kind == "html" and "Rainfall" in text and "https://other.org/x" in links
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Mechanism: heat leads to expansion.")
    kind, text, _ = r.parse(d.tobytes(), "application/pdf")
    assert kind == "pdf" and "expansion" in text


def test_stops_when_search_space_is_exhausted(tmp_path):
    eng, spy, _ = make(tmp_path)
    eng.run("x")
    rounds = [e for e in spy.events if isinstance(e, tuple)]
    assert len(rounds) < 8


def test_bandit_respects_eligibility():
    b = Bandit(list("abcd"))
    assert set(b.pick(4, {"b", "c"})) == {"b", "c"}


def test_reader_fetches_pubmed_via_eutils_and_parses_plain_text(tmp_path):
    r = Reader(cache=str(tmp_path))
    assert "efetch.fcgi?db=pubmed&id=31881139" in r.fetch_url("https://pubmed.ncbi.nlm.nih.gov/31881139/")
    assert r.fetch_url("https://example.org/a") == "https://example.org/a"
    assert r.parse(b"Abstract: fasting lowers insulin.", "text/plain; charset=utf-8") == ("text", "Abstract: fasting lowers insulin.", ())


def test_source_retries_with_keyword_query_when_empty():
    from deepresearch.sources import Source

    class Strict(Source):
        name = "strict"
        seen = []

        def search(self, query, lang, region, n):
            self.seen.append(query)
            return [("https://x.org/a", "")] if len(query.split()) <= 4 else []

    s = Strict()
    hits = s.hits("does time restricted eating improve insulin resistance independently", "en", "us-en", 3)
    assert [h.url for h in hits] == ["https://x.org/a"] and len(s.seen) == 2


class AlwaysMore:
    def score(self, feats):
        return [{"recommended_action": "NeedsMoreResearch"} for _ in feats]


def test_needs_more_research_widens_languages_queries_and_budget(tmp_path):
    docs = build(1)
    bus, deepened = EventBus(), []
    bus.on("deepen", lambda **kw: deepened.append(kw))
    cfg = Config(max_rounds=2, max_docs=10, max_deepen=1, deepen_rounds=2, deepen_docs=10)
    eng = DeepResearch([FakeSource(docs)], FakeReader(docs), fake_llm, langs=("en",), extra_regions=(), scorer=AlwaysMore(), bus=bus, cfg=cfg, widen_langs=("fr", "zh"), widen_regions=("za-en",))
    rep = eng.run("x")
    assert len(deepened) == 1
    assert {"ddg:fr:fr-fr", "ddg:zh:cn-zh", "ddg:en:za-en"} <= set(deepened[0]["arms"])
    assert "A B controlled trial" in deepened[0]["queries"] and "A B controlled trial" in eng.queries
    assert 10 < len(eng.seen) <= 20
    assert cfg.max_docs == 10, "the caller's Config must not be mutated"
    assert any(r["gaps"] for r in rep)


def test_no_deepening_when_causal_model_is_satisfied(tmp_path):
    class Satisfied:
        def score(self, feats):
            return [{"recommended_action": "DirectCausal"} for _ in feats]

    docs = build(1)
    bus, deepened = EventBus(), []
    bus.on("deepen", lambda **kw: deepened.append(kw))
    eng = DeepResearch([FakeSource(docs)], FakeReader(docs), fake_llm, langs=("en",), extra_regions=(), scorer=Satisfied(), bus=bus, cfg=Config(max_rounds=2, max_deepen=2), widen_langs=("fr",))
    rep = eng.run("x")
    assert not deepened and not any(r["gaps"] for r in rep)


def test_reader_uses_text_supplied_by_social_sources(tmp_path):
    from deepresearch.core import Hit

    r = Reader(cache=str(tmp_path))
    h = Hit("https://news.ycombinator.com/item?id=1", "", "en", "us-en", "hn:en:us-en", "We tried a four-day week for a year; output went up because recurring meetings were cut in half.", "pat@news.ycombinator.com", "comment")
    d = r.read(h)
    assert (d.domain, d.kind, d.via) == ("pat@news.ycombinator.com", "comment", "hn")
    assert r.read(Hit("https://x.org", text="too short", arm="hn:en:us-en")) is None


def test_unreachable_source_is_dropped_for_the_rest_of_the_run(tmp_path):
    from deepresearch.sources import Source

    class Down(Source):
        name = "down"
        calls = 0

        def search(self, query, lang, region, n):
            self.calls += 1
            raise OSError("blocked")

    docs, down = build(1), Down()
    eng = DeepResearch([FakeSource(docs), down], FakeReader(docs), fake_llm, langs=("en", "fr", "zh", "ar"), extra_regions=(), cfg=Config(max_rounds=6, arms_per_round=4))
    eng.run("x")
    assert down.dead and down.calls == Down.dead_after
    assert eng.docs
