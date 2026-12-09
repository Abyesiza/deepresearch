export type Depth = "quick" | "standard" | "deep";

export type Stage = "starting" | "planning" | "searching" | "writing" | "done";

export type Obs = { h: number; stance: number; conf: number };

export type Source = {
  url: string;
  domain: string;
  region: string;
  lang: string;
  kind: string;
  snippet: string;
  obs: Obs[];
};

export type Round = { n: number; docs: number; arms: string[] };

export type Verdict = "supported" | "refuted" | "uncertain";

export type ReportRow = {
  hypothesis: string;
  p_true: number;
  ci90: [number, number];
  verdict: Verdict;
  conflict: number;
  ess: number;
  independent_clusters: number;
  regions: string[];
  features: number[];
  causal_label: string | null;
  support: [string, number][];
  dissent: [string, number][];
};

export type ResearchState = {
  status: "idle" | "running" | "done" | "error";
  stage: Stage;
  question: string;
  depth: Depth;
  hypotheses: string[];
  queries: string[];
  rounds: Round[];
  p: number[];
  lo: number[];
  hi: number[];
  sources: Source[];
  report: ReportRow[] | null;
  answer: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
};
