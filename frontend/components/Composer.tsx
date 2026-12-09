"use client";

import { useState, type FormEvent, type KeyboardEvent } from "react";
import type { Depth } from "@/lib/types";

const DEPTHS: { id: Depth; label: string; hint: string }[] = [
  { id: "quick", label: "Quick", hint: "~2–5 min · up to 48 sources · 1 deepening pass" },
  { id: "standard", label: "Standard", hint: "~5–12 min · up to 160 sources · 2 deepening passes" },
  { id: "deep", label: "Deep", hint: "15+ min · up to 700 sources · 3 deepening passes" },
];

export function Composer({ onSubmit, initial = "" }: { onSubmit: (q: string, d: Depth) => void; initial?: string }) {
  const [q, setQ] = useState(initial);
  const [depth, setDepth] = useState<Depth>("quick");
  const ok = q.trim().length >= 3;

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (ok) onSubmit(q.trim(), depth);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form className="composer" onSubmit={submit}>
      <textarea
        className="composer__input"
        value={q}
        onChange={(e) => setQ(e.target.value.slice(0, 500))}
        onKeyDown={onKey}
        placeholder="Ask a research question…"
        rows={3}
        autoFocus
        aria-label="Research question"
      />
      <div className="composer__bar">
        <div className="segmented" role="radiogroup" aria-label="Research depth">
          {DEPTHS.map((d) => (
            <button
              key={d.id}
              type="button"
              role="radio"
              aria-checked={depth === d.id}
              className={`segmented__item${depth === d.id ? " is-active" : ""}`}
              onClick={() => setDepth(d.id)}
              title={d.hint}
            >
              {d.label}
            </button>
          ))}
        </div>
        <button className="btn btn--primary" type="submit" disabled={!ok}>
          Research
          <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M3 8h10M9 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
      </div>
      <p className="helper composer__helper">
        {DEPTHS.find((d) => d.id === depth)?.hint} · Enter to start, Shift+Enter for a new line
      </p>
    </form>
  );
}
