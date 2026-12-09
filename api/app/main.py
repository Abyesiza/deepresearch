import json
import os
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import causal_model
from deepresearch.core import EventBus, Subscriber
from deepresearch.engine import Config, DeepResearch, Logger, TrainRecorder
from deepresearch.gemini import DEFAULT_MODELS, Gemini
from deepresearch.reader import Reader
from deepresearch.scorer import PyScorer
from deepresearch.sources import ArxivSource, DDGSource, PubMedSource, WikiSource

API = Path(__file__).resolve().parent.parent
load_dotenv(API.parent / ".env")
load_dotenv(API / ".env")
DATA = API / "data"
MODEL = DATA / "model.json"

DEPTHS = {
    "quick": dict(
        cfg=Config(max_rounds=3, arms_per_round=5, queries_per_round=2, hits_per_query=4, max_docs=24, links_per_round=3, max_new_queries=3, workers=6),
        langs=("en", "fr", "es", "de"),
        extra_regions=("uk-en", "in-en"),
    ),
    "standard": dict(
        cfg=Config(max_rounds=5, arms_per_round=6, queries_per_round=3, hits_per_query=6, max_docs=80, links_per_round=8, max_new_queries=4, workers=8),
        langs=("en", "fr", "de", "es", "pt", "ar", "zh", "ja", "ru", "hi"),
        extra_regions=("uk-en", "in-en", "au-en", "za-en"),
    ),
    "deep": dict(cfg=Config(), langs=("en", "fr", "de", "es", "pt", "ar", "zh", "ja", "ru", "hi"), extra_regions=("uk-en", "in-en", "au-en", "za-en")),
}

ANSWER = (
    "You write the final answer of a deep-research run. You receive the user's question, the hypotheses with calibrated "
    "probabilities (p_true, 90% interval, verdict, conflict, independent source clusters, causal label) and the sources read. "
    "Answer the question directly in 2-4 short paragraphs, state confidence honestly, mention meaningful dissent and what remains "
    "uncertain, and cite sources inline by domain in square brackets like [example.org]. Plain text only: no headings, no bold; "
    "you may use '- ' bullet lines. Never invent sources or numbers that are not in the input."
)

_llm = None
_llm_lock = threading.Lock()


def llm():
    global _llm
    with _llm_lock:
        if _llm is None:
            _llm = Gemini()
        return _llm


@asynccontextmanager
async def lifespan(_):
    DATA.mkdir(exist_ok=True)
    causal_model.load(MODEL)  # pretrains and caches the model on first boot
    yield


app = FastAPI(title="DeepResearch API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000").split(",")],
    allow_methods=["GET"],
    allow_headers=["*"],
)


class Cancelled(Exception):
    pass


class Stream(Subscriber):
    """Bridges engine events to an SSE queue and aborts the run when the client goes away."""

    def __init__(self, q, cancel):
        self.q, self.cancel, self.eng, self.sent = q, cancel, None, set()

    def push(self, event, data):
        self.q.put((event, data))

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()

    def on_plan(self, hyps, queries):
        self.check()
        self.push("plan", {"hypotheses": hyps, "queries": queries})

    def on_round(self, n, docs, p, lo, hi, arms):
        self.check()
        obs = {}
        for o in self.eng.obs:
            obs.setdefault(o.url, []).append({"h": o.hyp, "stance": round(o.stance, 2), "conf": round(o.conf, 2)})
        new = [d for u, d in self.eng.docs.items() if u not in self.sent]
        self.sent.update(d.url for d in new)
        self.push("round", {
            "n": n, "docs": docs, "p": p.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "arms": arms,
            "queries": list(self.eng.queries),
            "sources": [{"url": d.url, "domain": d.domain, "region": d.region, "lang": d.lang, "kind": d.kind, "snippet": " ".join(d.text[:280].split()), "obs": obs.get(d.url, [])} for d in new],
        })


def answer(question, report, docs):
    brief = [{k: r[k] for k in ("hypothesis", "p_true", "ci90", "verdict", "conflict", "independent_clusters", "causal_label", "support", "dissent")} for r in report]
    sources = [{"domain": d.domain, "url": d.url, "excerpt": d.text[:300]} for d in list(docs.values())[:40]]
    return llm().text(ANSWER, json.dumps({"question": question, "hypotheses": brief, "sources": sources}, ensure_ascii=False), json_mode=False).strip()


def research(question, depth, q, cancel):
    try:
        preset = DEPTHS[depth]
        bus, stream = EventBus(), Stream(q, cancel)
        stream.attach(bus)
        Logger().attach(bus)
        TrainRecorder(str(DATA / "train.jsonl")).attach(bus)
        eng = DeepResearch(
            [DDGSource(), WikiSource(), PubMedSource(), ArxivSource()], Reader(cache=str(API / ".cache")), llm(),
            langs=preset["langs"], extra_regions=preset["extra_regions"], scorer=PyScorer(str(MODEL)), bus=bus, cfg=preset["cfg"],
        )
        stream.eng = eng
        q.put(("status", {"stage": "planning"}))
        try:
            report = eng.run(question)
        except KeyError:
            raise RuntimeError(f"Gemini did not return a research plan. {llm().last_error or ''}".strip())
        if not report:
            raise RuntimeError("No usable evidence was found for this question. Try rephrasing it or using a deeper search.")
        q.put(("report", {"report": report}))
        stream.check()
        q.put(("status", {"stage": "writing"}))
        q.put(("answer", {"text": answer(question, report, eng.docs) or "The model returned no written summary; see the hypothesis breakdown below."}))
    except Cancelled:
        return
    except Exception as e:
        q.put(("failure", {"message": str(e)}))
    finally:
        q.put(("end", {}))


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/health")
def health():
    return {"ok": True, "llm": os.environ.get("GEMINI_MODEL", DEFAULT_MODELS).split(","), "key": bool(os.environ.get("GEMINI_API_KEY")), "scorer": "python"}


@app.get("/api/research")
def stream_research(q: str = Query(..., min_length=3, max_length=500), depth: str = "quick"):
    if depth not in DEPTHS:
        raise HTTPException(400, f"depth must be one of {list(DEPTHS)}")
    try:
        llm()
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    events, cancel = queue.Queue(), threading.Event()
    threading.Thread(target=research, args=(q.strip(), depth, events, cancel), daemon=True).start()

    def gen():
        started = time.time()
        try:
            yield sse("status", {"stage": "starting", "depth": depth})
            while True:
                try:
                    event, data = events.get(timeout=15)
                except queue.Empty:
                    yield f": keepalive {int(time.time() - started)}s\n\n"
                    continue
                yield sse(event, data)
                if event == "end":
                    return
        finally:
            cancel.set()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
