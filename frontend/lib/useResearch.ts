"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Deepen, Depth, Ref, ReportRow, ResearchState, Source, Stage } from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type RoundEvent = {
  n: number;
  docs: number;
  p: number[];
  lo: number[];
  hi: number[];
  arms: string[];
  queries: string[];
  sources: Source[];
};

const initial: ResearchState = {
  status: "idle",
  stage: "starting",
  question: "",
  depth: "quick",
  hypotheses: [],
  queries: [],
  rounds: [],
  deepens: [],
  p: [],
  lo: [],
  hi: [],
  sources: [],
  report: null,
  answer: null,
  refs: [],
  error: null,
  startedAt: 0,
  finishedAt: 0,
};

export function useResearch() {
  const [state, setState] = useState<ResearchState>(initial);
  const es = useRef<EventSource | null>(null);

  const close = useCallback(() => {
    es.current?.close();
    es.current = null;
  }, []);

  useEffect(() => close, [close]);

  const start = useCallback(
    (question: string, depth: Depth) => {
      close();
      setState({ ...initial, status: "running", question, depth, startedAt: Date.now() });
      const src = new EventSource(`${API_URL}/api/research?${new URLSearchParams({ q: question, depth })}`);
      es.current = src;
      let ended = false;

      const on = <T,>(name: string, fn: (d: T) => void) =>
        src.addEventListener(name, (e) => fn(JSON.parse((e as MessageEvent).data) as T));

      on<{ stage: Stage }>("status", (d) => setState((s) => ({ ...s, stage: d.stage })));
      on<{ hypotheses: string[]; queries: string[] }>("plan", (d) =>
        setState((s) => ({ ...s, stage: "searching", hypotheses: d.hypotheses, queries: d.queries })),
      );
      on<RoundEvent>("round", (d) =>
        setState((s) => ({
          ...s,
          rounds: [...s.rounds, { n: d.n, docs: d.docs, arms: d.arms }],
          p: d.p,
          lo: d.lo,
          hi: d.hi,
          queries: d.queries,
          sources: [...s.sources, ...d.sources],
        })),
      );
      on<Deepen>("deepen", (d) => setState((s) => ({ ...s, deepens: [...s.deepens, d] })));
      on<{ report: ReportRow[] }>("report", (d) =>
        setState((s) => ({
          ...s,
          report: d.report,
          p: d.report.map((r) => r.p_true),
          lo: d.report.map((r) => r.ci90[0]),
          hi: d.report.map((r) => r.ci90[1]),
        })),
      );
      on<{ text: string; refs?: Ref[] }>("answer", (d) => setState((s) => ({ ...s, answer: d.text, refs: d.refs ?? [] })));
      on<{ message: string }>("failure", (d) => setState((s) => ({ ...s, status: "error", error: d.message })));
      on("end", () => {
        ended = true;
        close();
        setState((s) => ({
          ...s,
          status: s.status === "error" ? "error" : "done",
          stage: "done",
          finishedAt: Date.now(),
        }));
      });

      // EventSource auto-reconnects (which would restart the research), so close on any transport error.
      src.onerror = () => {
        if (ended) return;
        close();
        setState((s) => ({
          ...s,
          status: "error",
          finishedAt: Date.now(),
          error: s.hypotheses.length
            ? "The connection to the research API was lost."
            : `Could not reach the research API at ${API_URL}. Make sure it is running.`,
        }));
      };
    },
    [close],
  );

  const cancel = useCallback(() => {
    close();
    setState((s) =>
      s.status === "running" ? { ...s, status: "error", error: "Research stopped.", finishedAt: Date.now() } : s,
    );
  }, [close]);

  const reset = useCallback(() => {
    close();
    setState(initial);
  }, [close]);

  return { state, start, cancel, reset };
}
