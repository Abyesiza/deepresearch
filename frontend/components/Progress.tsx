import type { ResearchState } from "@/lib/types";

const STEPS = ["Plan", "Search & read", "Deepen", "Write answer"];

export function stepIndex(s: ResearchState) {
  if (s.status === "done" && s.answer) return 4;
  if (s.stage === "writing" || s.report) return 3;
  if (s.deepens.length) return 2;
  if (s.hypotheses.length) return 1;
  return 0;
}

export function Progress({ state }: { state: ResearchState }) {
  const at = stepIndex(state);
  const failed = state.status === "error";
  return (
    <ol className="steps" aria-label="Research progress">
      {STEPS.map((label, i) => {
        const skipped = i === 2 && at > 2 && !state.deepens.length;
        const cls = skipped ? "is-skipped" : i < at ? "is-done" : i === at ? (failed ? "is-failed" : state.status === "running" ? "is-active" : "") : "";
        return (
          <li key={label} className={`step ${cls}`}>
            <span className="step__dot" aria-hidden="true" />
            <span className="step__label">
              {label}
              {i === 2 && state.deepens.length ? ` ×${state.deepens.length}` : ""}
              {skipped ? " · not needed" : ""}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export function stageText(s: ResearchState) {
  if (s.stage === "starting" || s.stage === "planning") return "Framing the question into competing hypotheses…";
  if (s.stage === "writing") return "Writing the answer from the weighed evidence…";
  if (!s.rounds.length) return "Searching the web, news, papers and discussions across languages…";
  const r = s.rounds[s.rounds.length - 1];
  const d = s.deepens[s.deepens.length - 1];
  if (d) return `Deepening pass ${d.n} · round ${r.n} · ${r.docs} documents read · closing evidence gaps…`;
  return `Round ${r.n} done · ${r.docs} documents read · following up on uncertain hypotheses…`;
}

export function DeepenBanner({ state }: { state: ResearchState }) {
  const d = state.deepens[state.deepens.length - 1];
  if (!d) return null;
  const langs = [...new Set(d.arms.map((a) => a.split(":").slice(1).join(":")))];
  return (
    <div className="deepen">
      <p className="deepen__title">
        The causal model says {d.needs.length === 1 ? "1 hypothesis needs" : `${d.needs.length} hypotheses need`} more research
        <span className="helper"> · pass {d.n}</span>
      </p>
      <ul className="deepen__list">
        {d.needs.map((n) => (
          <li key={n.h}>
            <span className="mono helper">H{n.h + 1}</span>
            <span>{n.gaps.join(" · ")}</span>
          </li>
        ))}
      </ul>
      <p className="helper">
        Widening the search: {d.queries.length} gap-directed {d.queries.length === 1 ? "query" : "queries"}
        {langs.length ? ` · new languages/regions ${langs.join(", ")}` : ""} · larger document budget
      </p>
    </div>
  );
}
