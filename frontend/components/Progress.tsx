import type { ResearchState } from "@/lib/types";

const STEPS = ["Plan", "Search & read", "Weigh evidence", "Write answer"];

export function stepIndex(s: ResearchState) {
  if (s.status === "done" && s.answer) return 4;
  if (s.stage === "writing") return 3;
  if (s.report) return 3;
  if (s.hypotheses.length) return s.rounds.length ? 2 : 1;
  return 0;
}

export function Progress({ state }: { state: ResearchState }) {
  const at = stepIndex(state);
  const failed = state.status === "error";
  return (
    <ol className="steps" aria-label="Research progress">
      {STEPS.map((label, i) => {
        const cls = i < at ? "is-done" : i === at ? (failed ? "is-failed" : state.status === "running" ? "is-active" : "") : "";
        return (
          <li key={label} className={`step ${cls}`}>
            <span className="step__dot" aria-hidden="true" />
            <span className="step__label">{label}</span>
          </li>
        );
      })}
    </ol>
  );
}

export function stageText(s: ResearchState) {
  if (s.stage === "starting" || s.stage === "planning") return "Framing the question into competing hypotheses…";
  if (s.stage === "writing") return "Writing the answer from the weighed evidence…";
  if (!s.rounds.length) return "Searching across languages and sources, reading the first documents…";
  const r = s.rounds[s.rounds.length - 1];
  return `Round ${r.n} done · ${r.docs} documents read · following up on uncertain hypotheses…`;
}
