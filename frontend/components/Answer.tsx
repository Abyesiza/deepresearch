import { Fragment, type ReactNode } from "react";
import type { Source } from "@/lib/types";

function inline(text: string, urls: Map<string, string>, key: string): ReactNode[] {
  return text.split(/(\[[^\]\n]{2,120}\])/g).map((part, i) => {
    const m = part.match(/^\[(.+)\]$/);
    if (!m) return <Fragment key={`${key}-${i}`}>{part}</Fragment>;
    const refs = m[1].split(/[,;]\s*/).map((d) => d.trim().replace(/^www\./, ""));
    if (!refs.every((d) => /^[\w.-]+\.[a-z]{2,}$/i.test(d))) return <Fragment key={`${key}-${i}`}>{part}</Fragment>;
    return (
      <span key={`${key}-${i}`} className="cites">
        {refs.map((d) => {
          const u = urls.get(d);
          return u ? (
            <a key={d} className="cite" href={u} target="_blank" rel="noreferrer noopener">
              {d}
            </a>
          ) : (
            <span key={d} className="cite">
              {d}
            </span>
          );
        })}
      </span>
    );
  });
}

export function Answer({ text, sources }: { text: string; sources: Source[] }) {
  const urls = new Map<string, string>();
  for (const s of sources) {
    const d = s.domain.replace(/^www\./, "");
    if (!urls.has(d)) urls.set(d, s.url);
  }
  const blocks = text.replace(/\*\*/g, "").split(/\n\s*\n/).filter((b) => b.trim());

  return (
    <div className="answer">
      {blocks.map((b, i) => {
        const lines = b.split("\n").filter((l) => l.trim());
        if (lines.every((l) => /^\s*[-•*]\s+/.test(l))) {
          return (
            <ul key={i}>
              {lines.map((l, j) => (
                <li key={j}>{inline(l.replace(/^\s*[-•*]\s+/, ""), urls, `${i}-${j}`)}</li>
              ))}
            </ul>
          );
        }
        return <p key={i}>{inline(lines.join(" "), urls, `${i}`)}</p>;
      })}
    </div>
  );
}
