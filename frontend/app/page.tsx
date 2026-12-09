"use client";

import { useEffect, useState } from "react";
import { Activity } from "@/components/Activity";
import { Answer } from "@/components/Answer";
import { Composer } from "@/components/Composer";
import { HypothesisList } from "@/components/HypothesisList";
import { Progress, DeepenBanner, stageText } from "@/components/Progress";
import { SourceList } from "@/components/SourceList";
import { useResearch } from "@/lib/useResearch";
import type { Depth } from "@/lib/types";

const EXAMPLES = [
  "Does intermittent fasting improve insulin sensitivity?",
  "Do four-day work weeks raise productivity?",
  "Is microplastic exposure linked to cardiovascular disease?",
  "Did remote work reduce urban housing demand?",
];

type Tab = "answer" | "evidence" | "sources" | "activity";

function useClock(active: boolean) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [active]);
  return now;
}

function elapsed(ms: number) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export default function Home() {
  const { state, start, cancel, reset } = useResearch();
  const [tab, setTab] = useState<Tab>("answer");
  const [draft, setDraft] = useState("");
  const now = useClock(state.status === "running");

  const run = (q: string, d: Depth) => {
    setTab("answer");
    setDraft(q);
    start(q, d);
  };

  if (state.status === "idle") {
    return (
      <main className="landing">
        <header className="topbar">
          <span className="brand">DeepResearch</span>
          <span className="helper">Gemini · multilingual · evidence-weighted</span>
        </header>
        <section className="hero">
          <h1 className="display">What should we find out?</h1>
          <p className="subhead">
            Ask a question. We frame competing hypotheses, search the web, news, papers and discussions across languages, and
            weigh what we read by independence and reliability — then keep digging wherever the evidence is still thin.
          </p>
          <Composer key={draft} onSubmit={run} initial={draft} />
          <div className="examples">
            {EXAMPLES.map((e) => (
              <button key={e} className="example" onClick={() => setDraft(e)}>
                {e}
              </button>
            ))}
          </div>
        </section>
        <footer className="footer helper">Answers are probabilistic summaries of public sources. Check the cited evidence.</footer>
      </main>
    );
  }

  const running = state.status === "running";
  const time = elapsed((state.finishedAt || Math.max(now, state.startedAt)) - state.startedAt);
  const tabs: { id: Tab; label: string; count?: number }[] = [
    { id: "answer", label: "Answer" },
    { id: "evidence", label: "Hypotheses", count: state.hypotheses.length || undefined },
    { id: "sources", label: "Sources", count: state.sources.length || undefined },
    { id: "activity", label: "Activity" },
  ];

  return (
    <main className="research">
      <header className="topbar topbar--sticky">
        <button className="brand brand--link" onClick={reset}>
          DeepResearch
        </button>
        <div className="topbar__actions">
          {running ? (
            <button className="btn btn--ghost" onClick={cancel}>
              Stop
            </button>
          ) : null}
          <button className="btn btn--outline" onClick={reset}>
            New research
          </button>
        </div>
      </header>

      <div className="column">
        <p className="helper eyebrow">
          <span className={`pulse${running ? " is-on" : ""}`} aria-hidden="true" />
          {running ? "Researching" : state.status === "error" ? "Stopped" : "Complete"} · {state.depth} · {time} ·{" "}
          {state.sources.length} sources{state.deepens.length ? ` · deepened ×${state.deepens.length}` : ""}
        </p>
        <h1 className="question">{state.question}</h1>
        <Progress state={state} />

        <nav className="tabs" role="tablist">
          {tabs.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={tab === t.id}
              className={`tab${tab === t.id ? " is-active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
              {t.count ? <span className="tab__count mono">{t.count}</span> : null}
            </button>
          ))}
        </nav>

        <section className="panel" role="tabpanel">
          {tab === "answer" ? (
            <>
              {state.error ? (
                <div className="alert" role="alert">
                  <p>{state.error}</p>
                  <button className="btn btn--outline btn--sm" onClick={() => run(state.question, state.depth)}>
                    Try again
                  </button>
                </div>
              ) : null}
              {state.answer ? (
                <>
                  <Answer text={state.answer} refs={state.refs} />
                  {state.report ? (
                    <div className="summary">
                      <h3 className="section-title">How the evidence stacks up</h3>
                      <HypothesisList hypotheses={state.hypotheses} p={state.p} lo={state.lo} hi={state.hi} report={state.report} compact />
                      <button className="btn btn--ghost btn--sm" onClick={() => setTab("evidence")}>
                        Full breakdown →
                      </button>
                    </div>
                  ) : null}
                </>
              ) : running ? (
                <div className="live">
                  <p className="live__status">
                    <span className="spinner" aria-hidden="true" />
                    {stageText(state)}
                  </p>
                  <DeepenBanner state={state} />
                  {state.hypotheses.length ? (
                    <>
                      <h3 className="section-title">Hypotheses under test</h3>
                      <HypothesisList hypotheses={state.hypotheses} p={state.p} lo={state.lo} hi={state.hi} report={state.report} compact />
                    </>
                  ) : (
                    <div className="skeleton">
                      <span />
                      <span />
                      <span />
                    </div>
                  )}
                </div>
              ) : null}
            </>
          ) : null}
          {tab === "evidence" ? (
            state.hypotheses.length ? (
              <HypothesisList hypotheses={state.hypotheses} p={state.p} lo={state.lo} hi={state.hi} report={state.report} />
            ) : (
              <p className="empty">Hypotheses appear once the research plan is ready.</p>
            )
          ) : null}
          {tab === "sources" ? <SourceList sources={state.sources} /> : null}
          {tab === "activity" ? <Activity state={state} /> : null}
        </section>
      </div>
    </main>
  );
}
