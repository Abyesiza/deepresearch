import type { ReportRow } from "@/lib/types";

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function HypothesisList({
  hypotheses,
  p,
  lo,
  hi,
  report,
  compact = false,
}: {
  hypotheses: string[];
  p: number[];
  lo: number[];
  hi: number[];
  report: ReportRow[] | null;
  compact?: boolean;
}) {
  return (
    <ol className="hyps">
      {hypotheses.map((h, i) => {
        const r = report?.[i];
        // Zero-width interval at exactly the prior means no source addressed this hypothesis.
        const has = p[i] !== undefined && !(Math.abs(p[i] - 0.5) < 0.005 && hi[i] - lo[i] < 0.005);
        return (
          <li key={i} className="hyp">
            <div className="hyp__head">
              <span className="hyp__id mono">H{i + 1}</span>
              <p className="hyp__text">{h}</p>
              {r ? <span className={`badge badge--${r.verdict}`}>{r.verdict}</span> : null}
            </div>
            <div className="meter" aria-label={has ? `Probability ${pct(p[i])}, 90% interval ${pct(lo[i])}–${pct(hi[i])}` : "Not yet estimated"}>
              <div className="meter__track">
                <span className="meter__mid" />
                {has ? (
                  <>
                    <span className="meter__band" style={{ left: pct(lo[i]), width: `${Math.max(0.6, (hi[i] - lo[i]) * 100)}%` }} />
                    <span className="meter__dot" style={{ left: pct(p[i]) }} />
                  </>
                ) : p[i] === undefined ? (
                  <span className="meter__pending" />
                ) : null}
              </div>
              <span className="meter__value mono">{has ? pct(p[i]) : "—"}</span>
            </div>
            {has ? (
              <p className="helper">
                90% interval {pct(lo[i])}–{pct(hi[i])}
              </p>
            ) : p[i] !== undefined ? (
              <p className="helper">No source has addressed this hypothesis yet</p>
            ) : null}
            {r && r.gaps?.length ? (
              <p className="gaps">
                <span className="gaps__k">Needs more research</span> {r.gaps.join(" · ")}
              </p>
            ) : null}
            {r && !compact ? (
              <>
                <div className="chips">
                  <span className="chip">
                    <span className="chip__k">independent clusters</span> {r.independent_clusters}
                  </span>
                  <span className="chip">
                    <span className="chip__k">conflict</span> {pct(r.conflict)}
                  </span>
                  <span className="chip">
                    <span className="chip__k">effective sources</span> {r.ess.toFixed(1)}
                  </span>
                  {r.causal_label ? (
                    <span className="chip">
                      <span className="chip__k">causal model</span> {r.causal_label.replace(/([a-z])([A-Z])/g, "$1 $2")}
                    </span>
                  ) : null}
                  {r.regions.length ? (
                    <span className="chip">
                      <span className="chip__k">regions</span> <span className="mono">{r.regions.join(" ")}</span>
                    </span>
                  ) : null}
                </div>
                {r.support.length || r.dissent.length ? (
                  <div className="sides">
                    <Side title="Agreeing sources" items={r.support} />
                    <Side title="Dissenting sources" items={r.dissent} />
                  </div>
                ) : null}
              </>
            ) : null}
          </li>
        );
      })}
    </ol>
  );
}

function Side({ title, items }: { title: string; items: [string, number][] }) {
  return (
    <div className="side">
      <p className="helper side__title">{title}</p>
      {items.length ? (
        <ul>
          {items.map(([d, t]) => (
            <li key={d}>
              <span>{d}</span>
              <span className="mono helper" title="Estimated source reliability">
                {pct(t)} reliable
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="helper muted">None</p>
      )}
    </div>
  );
}
