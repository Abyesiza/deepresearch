"use client";

import { useMemo, useState } from "react";
import type { Source } from "@/lib/types";

const CATEGORY: Record<string, string> = {
  ddg: "Web",
  wiki: "Encyclopedia",
  pubmed: "Academic",
  arxiv: "Academic",
  openalex: "Academic",
  gdelt: "News",
  hn: "Social",
  stackexchange: "Social",
  links: "Linked",
};

export const categoryOf = (via?: string) => CATEGORY[via ?? ""] ?? "Web";

export const category = (s: Source) => categoryOf(s.via);

const PLATFORM: Record<string, string> = { hn: "Hacker News", stackexchange: "Stack Exchange" };

const weight = (s: Source) => Math.max(0, ...s.obs.map((o) => Math.abs(o.stance) * o.conf));

export function SourceList({ sources }: { sources: Source[] }) {
  const [all, setAll] = useState(false);
  const [cat, setCat] = useState("All");
  const sorted = useMemo(() => [...sources].sort((a, b) => weight(b) - weight(a)), [sources]);
  const counts = useMemo(() => {
    const c = new Map<string, number>();
    for (const s of sources) c.set(category(s), (c.get(category(s)) ?? 0) + 1);
    return c;
  }, [sources]);
  const inCat = sorted.filter((s) => cat === "All" || category(s) === cat);
  const relevant = inCat.filter((s) => weight(s) >= 0.3);
  const shown = all ? inCat : relevant;

  if (!sources.length) return <p className="empty">Sources appear here as they are read.</p>;

  return (
    <div>
      <div className="filters" role="tablist" aria-label="Source type">
        {["All", ...[...counts.keys()].sort()].map((c) => (
          <button key={c} role="tab" aria-selected={cat === c} className={`filter${cat === c ? " is-active" : ""}`} onClick={() => setCat(c)}>
            {c}
            <span className="mono">{c === "All" ? sources.length : counts.get(c)}</span>
          </button>
        ))}
      </div>
      <div className="list-head">
        <p className="helper">
          {relevant.length} relevant of {inCat.length} read · sorted by strength of evidence
        </p>
        <button className="btn btn--ghost btn--sm" onClick={() => setAll((v) => !v)}>
          {all ? "Relevant only" : "Show all"}
        </button>
      </div>
      <ul className="sources">
        {shown.map((s) => {
          const social = category(s) === "Social";
          const [who, host] = social && s.domain.includes("@") ? s.domain.split("@") : [null, s.domain];
          return (
            <li key={s.url} className="source">
              <a href={s.url} target="_blank" rel="noreferrer noopener" className="source__link">
                <span className="source__mark" aria-hidden="true">
                  {(who ?? host).replace(/^www\./, "")[0]?.toUpperCase()}
                </span>
                <span className="source__body">
                  <span className="source__top">
                    <span className="source__domain">{who ? `${who} · ${PLATFORM[s.via ?? ""] ?? host}` : host}</span>
                    <span className={`tag tag--${category(s).toLowerCase()}`}>{category(s)}</span>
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
          );
        })}
      </ul>
      {!shown.length ? <p className="empty">No source in this view has taken a clear position yet.</p> : null}
    </div>
  );
}
