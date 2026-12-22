// Types mirroring the FastAPI responses (see backend/app/services/analyzer.py).

export type Label = "negative" | "neutral" | "positive";
export type Probs = Record<Label, number>;
export type Mode = "ensemble" | "fast";
export type AnalyzerName = "emotion" | "irony" | "toxicity" | "aspects";

export interface Aspect {
  term: string;
  category: string;
  label: Label;
  confidence: number;
  probabilities: Probs;
  evidence: string;
  start: number;
  end: number;
}

export interface AspectCategory {
  category: string;
  label: Label;
  mentions: number;
  probabilities: Probs;
  terms: string[];
}

export interface Emotion {
  scores: Record<string, number>;
  detected: { label: string; score: number }[];
  ekman: Record<string, number>;
  dominant: string;
}

export interface ExplanationToken {
  text: string;
  start: number;
  end: number;
  score: number;
  raw: number;
}

export interface Explanation {
  method: string;
  target: Label;
  steps: number;
  text: string;
  tokens: ExplanationToken[];
  prob_input: number;
  prob_baseline: number;
  convergence_delta: number;
}

export interface Report {
  id?: string;
  created_at?: string;
  text: string;
  cleaned_text: string;
  sentiment: {
    label: Label;
    confidence: number;
    score: number;
    probabilities: Probs;
    method: string;
    models: Record<string, Probs>;
  };
  emotion?: Emotion;
  irony?: { probability: number; is_ironic: boolean; models_disagree: boolean | null; rule: string };
  toxicity?: { scores: Record<string, number>; is_toxic: boolean; max_label: string };
  aspects?: Aspect[];
  aspect_categories?: AspectCategory[];
  is_mixed?: boolean;
  sentences?: { text: string; label: Label; score: number; probabilities: Probs }[];
  explanation?: Explanation | null;
  keywords?: { phrase: string; score: number }[];
  stats?: Record<string, number>;
  timings_ms: Record<string, number>;
}

export interface AnalyzeOptions {
  mode: Mode;
  analyzers: AnalyzerName[];
  explain: boolean;
  custom_aspects: string[];
}

export interface Example { title: string; text: string }

export interface Topic {
  id: number;
  label: string;
  terms: string[];
  size: number;
  sentiment: Record<Label, number>;
  net_sentiment: number;
  examples: string[];
}

export interface PostRef { index: number; text: string; score: number; label: Label }

export interface Summary {
  total: number;
  counts: Record<Label, number>;
  net_sentiment: number;
  avg_confidence: number;
  avg_score: number;
  confidence_histogram: number[];
  emotions?: Record<string, number>;
  top_emotions?: { label: string; count: number }[];
  irony_rate?: number;
  toxicity_rate?: number;
  mixed_rate?: number;
  aspects?: ({ category: string; total: number; net_sentiment: number } & Record<Label, number>)[];
  top_aspect_terms?: { term: string; label: Label; count: number }[];
  drivers: { negative: Driver[]; positive: Driver[] };
  most_negative: PostRef[];
  most_positive: PostRef[];
  needs_review: PostRef[];
  trend?: ({ bucket: string; total: number; net_sentiment: number; avg_score: number } & Record<Label, number>)[];
  topics?: {
    k: number;
    silhouette: Record<string, number>;
    topics: Topic[];
    points: { x: number; y: number; topic: number; label: Label }[];
  } | null;
}

export interface Driver { term: string; z: number; positive_docs: number; negative_docs: number }

export interface JobStatus {
  id: string;
  name: string;
  status: "queued" | "running" | "completed" | "failed";
  total: number;
  processed: number;
  error: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface BatchRow {
  index: number;
  text: string;
  label: Label;
  confidence: number;
  score: number;
  probabilities: Probs;
  emotion?: string | null;
  is_ironic?: boolean | null;
  is_toxic?: boolean | null;
  aspects: { term: string; category: string; label: Label }[];
  date?: string | null;
  topic?: number;
  meta?: Record<string, unknown>;
}

export interface BatchResults { job: JobStatus; summary: Summary; rows: BatchRow[] }

export interface Preview {
  filename: string;
  rows: number;
  columns: string[];
  suggested_text_column: string | null;
  suggested_date_column: string | null;
  sample: Record<string, unknown>[];
}

export interface SourceInfo { id: string; name: string; query_label: string; placeholder: string; available: boolean }

export interface SourceItem {
  id: string;
  text: string;
  author: string | null;
  created_at: string | null;
  url: string;
  source: string;
  engagement: number;
  label: Label;
  confidence: number;
  score: number;
  probabilities: Probs;
  emotion: string;
  emotions: { label: string; score: number }[];
  is_ironic: boolean;
  is_toxic: boolean;
  aspects: { term: string; label: Label }[];
}

export interface SourceResult { source: string; query: string; items: SourceItem[]; summary: Summary }

export interface HistoryItem {
  id: string;
  created_at: string;
  source: string;
  text: string;
  label: Label;
  confidence: number;
  score: number;
  dominant_emotion: string | null;
}

export interface HistoryStats {
  counts: Partial<Record<Label, number>>;
  total: number;
  avg_score: number;
  daily: ({ date: string } & Record<Label, number>)[];
  emotions: { label: string; count: number }[];
}

export interface Health {
  status: string;
  version: string;
  device: string;
  torch: string;
  python: string;
  models_loaded: string[];
  models_total: number;
  stacker: boolean;
}

export interface ModelInfo {
  key: string;
  model_id: string;
  task: string;
  description: string;
  trained_on: string;
  loaded: boolean;
  labels: string[];
  parameters_m: number | null;
  load_seconds: number | null;
  items_processed: number;
  avg_ms_per_item: number | null;
}

export interface Metrics {
  accuracy: number;
  macro_f1: number;
  macro_recall: number;
  log_loss: number;
  ece: number;
  per_class: Record<Label, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: number[][];
}

export interface Bootstrap { mean: number; ci95: [number, number]; p_value_one_sided: number }

export interface Benchmark {
  dataset: string;
  splits: { meta_train: string; n_meta_train: number; evaluation: string; n_test: number };
  labels: Label[];
  class_distribution?: Record<"validation" | "test", Probs>;
  results: Record<string, Metrics>;
  ablations: { groups: string[]; n_features: number; C: number; cv_macro_f1: number; contaminated: boolean; test: Metrics }[];
  served: string;
  selected_stacker: { groups: string[]; C: number };
  contamination: Record<string, { val_accuracy: number; test_accuracy: number; gap: number; contaminated: boolean }>;
  bootstrap: Record<string, Bootstrap>;
  improvement_vs_baseline: {
    macro_f1: number;
    accuracy: number;
    macro_recall: number;
    ece: number;
    bootstrap_macro_f1: Bootstrap;
  };
  throughput_items_per_s_cpu: Record<string, number>;
  generated_at: string;
}

export interface SystemMetrics {
  uptime_s: number;
  predictions: Record<string, number>;
  routes: { route: string; count: number; p50: number; p95: number; p99: number }[];
  recent: { t: number; route: string; ms: number }[];
}
