import { Fragment, type ReactNode } from "react";
import { categoryOf } from "@/components/SourceList";
import type { Ref } from "@/lib/types";

const CITE = /(\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\])/g;

function inline(text: string, refs: Map<number, Ref>, key: string): ReactNode[] {
  return text.split(CITE).map((part, i) => {
    const k = `${key}-${i}`;
    if (!/^\[\s*\d/.test(part)) return <Fragment key={k}>{part}</Fragment>;
    const ids = [...new Set(part.match(/\d+/g)!.map(Number))];
    return (
      <span key={k} className="cites">
        {ids.map((id) => {
          const r = refs.get(id);
          return r ? (
            <a key={id} className="cite mono" href={r.url} target="_blank" rel="noreferrer noopener" title={`${r.domain} — ${r.url}`}>
              {id}
            </a>
          ) : (
            <span key={id} className="cite mono">
              {id}
            </span>
          );
        })}
      </span>
    );
  });
}

export function Answer({ text, refs }: { text: string; refs: Ref[] }) {
  const byId = new Map(refs.map((r) => [r.id, r]));
  const blocks = text.replace(/\*\*/g, "").split(/\n\s*\n/).filter((b) => b.trim());
  const cited = new Set((text.match(CITE) ?? []).flatMap((c) => c.match(/\d+/g)!.map(Number)));
  const used = refs.filter((r) => cited.has(r.id));

  return (
    <>
      <div className="answer">
        {blocks.map((b, i) => {
          const lines = b.split("\n").filter((l) => l.trim());
          if (lines.every((l) => /^\s*[-•*]\s+/.test(l))) {
            return (
              <ul key={i}>
                {lines.map((l, j) => (
                  <li key={j}>{inline(l.replace(/^\s*[-•*]\s+/, ""), byId, `${i}-${j}`)}</li>
                ))}
              </ul>
            );
          }
          return <p key={i}>{inline(lines.join(" "), byId, `${i}`)}</p>;
        })}
      </div>
      {used.length ? (
        <ol className="refs">
          {used.map((r) => (
            <li key={r.id}>
              <span className="refs__n mono">{r.id}</span>
              <a href={r.url} target="_blank" rel="noreferrer noopener">
                <span className="refs__domain">{r.domain}</span>
                {r.via ? <span className={`tag tag--${categoryOf(r.via).toLowerCase()}`}>{categoryOf(r.via)}</span> : null}
                <span className="refs__url">{r.url.replace(/^https?:\/\/(www\.)?/, "")}</span>
              </a>
            </li>
          ))}
        </ol>
      ) : null}
    </>
  );
}
