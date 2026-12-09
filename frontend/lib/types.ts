export type Depth = "quick" | "standard" | "deep";

export type Stage = "starting" | "planning" | "searching" | "writing" | "done";

export type Obs = { h: number; stance: number; conf: number };

export type Source = {
  url: string;
  domain: string;
  region: string;
  lang: string;
  kind: string;
  via?: string;
  snippet: string;
  obs: Obs[];
};

export type Deepen = {
  n: number;
  needs: { h: number; hypothesis: string; gaps: string[] }[];
  queries: string[];
  arms: string[];
};

export type Round = { n: number; docs: number; arms: string[] };

export type Ref = { id: number; url: string; domain: string; kind?: string; via?: string };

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
  gaps?: string[];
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
  deepens: Deepen[];
  p: number[];
  lo: number[];
  hi: number[];
  sources: Source[];
  report: ReportRow[] | null;
  answer: string | null;
  refs: Ref[];
  error: string | null;
  startedAt: number;
  finishedAt: number;
};
