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
      {state.deepens.length ? (
        <section>
          <h3 className="section-title">Deepening passes</h3>
          <ul className="rounds">
            {state.deepens.map((d) => (
              <li key={d.n}>
                <div className="rounds__head">
                  <span>Pass {d.n}</span>
                  <span className="helper">
                    {d.needs.length} hypotheses flagged NeedsMoreResearch · {d.queries.length} new queries · {d.arms.length} new search arms
                  </span>
                </div>
                <ul className="queries">
                  {d.needs.map((n) => (
                    <li key={n.h}>
                      <span className="mono helper">H{n.h + 1}</span>
                      <span className="muted">{n.gaps.join(" · ")}</span>
                    </li>
                  ))}
                </ul>
                {d.arms.length ? (
                  <div className="chips">
                    {d.arms.map((a) => (
                      <span key={a} className="chip mono">
                        {a}
                      </span>
                    ))}
                  </div>
                ) : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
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
