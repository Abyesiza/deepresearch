import type { ResearchState } from "@/lib/types";

export function Activity({ state }: { state: ResearchState }) {
  return (
    <div className="activity">
      <section>
        <h3 className="section-title">Search queries</h3>
        {state.queries.length ? (
          <ul className="queries">
            {state.queries.map((q, i) => (
              <li key={q}>
                <span className="mono helper">{String(i + 1).padStart(2, "0")}</span>
                <span>{q}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">Waiting for the research plan…</p>
        )}
      </section>
      <section>
        <h3 className="section-title">Rounds</h3>
        {state.rounds.length ? (
          <ul className="rounds">
            {state.rounds.map((r) => (
              <li key={r.n}>
                <div className="rounds__head">
                  <span>Round {r.n}</span>
                  <span className="helper">{r.docs} documents read</span>
                </div>
                <div className="chips">
                  {r.arms.map((a) => (
                    <span key={a} className="chip mono">
                      {a}
                    </span>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">No round completed yet.</p>
        )}
      </section>
    </div>
  );
}
