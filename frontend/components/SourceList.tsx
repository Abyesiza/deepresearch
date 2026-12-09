"use client";

import { useMemo, useState } from "react";
import type { Source } from "@/lib/types";

const weight = (s: Source) => Math.max(0, ...s.obs.map((o) => Math.abs(o.stance) * o.conf));

export function SourceList({ sources }: { sources: Source[] }) {
  const [all, setAll] = useState(false);
  const sorted = useMemo(() => [...sources].sort((a, b) => weight(b) - weight(a)), [sources]);
  const relevant = sorted.filter((s) => weight(s) >= 0.3);
  const shown = all ? sorted : relevant;

  if (!sources.length) return <p className="empty">Sources appear here as they are read.</p>;

  return (
    <div>
      <div className="list-head">
        <p className="helper">
          {relevant.length} relevant of {sources.length} read · sorted by strength of evidence
        </p>
        <button className="btn btn--ghost btn--sm" onClick={() => setAll((v) => !v)}>
          {all ? "Relevant only" : "Show all"}
        </button>
      </div>
      <ul className="sources">
        {shown.map((s) => (
          <li key={s.url} className="source">
            <a href={s.url} target="_blank" rel="noreferrer noopener" className="source__link">
              <span className="source__mark" aria-hidden="true">
                {s.domain.replace(/^www\./, "")[0]?.toUpperCase()}
              </span>
              <span className="source__body">
                <span className="source__top">
                  <span className="source__domain">{s.domain}</span>
                  <span className="mono helper">
                    {s.kind} · {s.lang} · {s.region}
                  </span>
                </span>
                <span className="source__snippet">{s.snippet}</span>
                {s.obs.length ? (
                  <span className="stances">
                    {s.obs.map((o) => (
                      <span key={o.h} className={`stance ${o.stance > 0.15 ? "stance--pro" : o.stance < -0.15 ? "stance--con" : ""}`}>
                        H{o.h + 1} {o.stance > 0.15 ? "supports" : o.stance < -0.15 ? "contradicts" : "neutral"}
                        <span className="mono"> {Math.round(o.conf * 100)}%</span>
                      </span>
                    ))}
                  </span>
                ) : null}
              </span>
            </a>
          </li>
        ))}
      </ul>
      {!shown.length ? <p className="empty">No source has taken a clear position yet.</p> : null}
    </div>
  );
}
