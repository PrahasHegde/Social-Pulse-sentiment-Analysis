import type {
  AnalyzeOptions, BatchResults, Benchmark, Example, Health, HistoryItem, HistoryStats, JobStatus,
  ModelInfo, Preview, Report, SourceInfo, SourceResult, SystemMetrics,
} from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      // FastAPI: {detail: "..."} or {detail: [{msg, loc}, ...]} for validation errors
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, message);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  analyze: (text: string, opts: AnalyzeOptions, save = true) => request<Report>("/api/analyze", json({ text, save, ...opts })),
  examples: () => request<Example[]>("/api/examples"),

  previewFile: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<Preview>("/api/batch/preview", { method: "POST", body: fd });
  },
  uploadBatch: (file: File, textColumn: string, dateColumn: string | null, mode: string, analyzers: string[]) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("text_column", textColumn);
    if (dateColumn) fd.append("date_column", dateColumn);
    fd.append("mode", mode);
    fd.append("analyzers", analyzers.join(","));
    return request<{ job_id: string; total: number }>("/api/batch/upload", { method: "POST", body: fd });
  },
  sampleFile: async () => {
    const res = await fetch(`${BASE}/api/batch/sample`);
    return new File([await res.blob()], "example_sample.csv", { type: "text/csv" });
  },
  jobs: () => request<JobStatus[]>("/api/batch"),
  job: (id: string) => request<JobStatus>(`/api/batch/${id}`),
  jobResults: (id: string) => request<BatchResults>(`/api/batch/${id}/results`),
  deleteJob: (id: string) => request<void>(`/api/batch/${id}`, { method: "DELETE" }),
  exportUrl: (id: string) => `${BASE}/api/batch/${id}/export`,

  sources: () => request<SourceInfo[]>("/api/sources"),
  fetchSource: (source: string, query: string, limit: number, mode: string) =>
    request<SourceResult>("/api/sources/analyze", json({ source, query, limit, mode })),

  history: (params: { q?: string; label?: string; limit?: number; offset?: number }) => {
    const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== "").map(([k, v]) => [k, String(v)]));
    return request<{ total: number; items: HistoryItem[] }>(`/api/history?${qs}`);
  },
  historyItem: (id: string) => request<Report>(`/api/history/${id}`),
  historyStats: () => request<HistoryStats>("/api/history/stats"),
  deleteHistory: (id: string) => request<void>(`/api/history/${id}`, { method: "DELETE" }),

  health: () => request<Health>("/api/system/health"),
  models: () => request<ModelInfo[]>("/api/system/models"),
  warmup: () => request<{ status: string }>("/api/system/warmup", { method: "POST" }),
  benchmark: () => request<Benchmark>("/api/system/benchmark"),
  metrics: () => request<SystemMetrics>("/api/system/metrics"),
};
