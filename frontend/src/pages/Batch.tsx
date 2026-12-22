import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Download, FileSpreadsheet, FileUp, Loader2, Play, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { api } from "@/api/client";
import type { AnalyzerName, BatchRow, Label, Mode, Preview } from "@/api/types";
import { Insights } from "@/components/Insights";
import { PageHeader } from "@/components/Layout";
import { AspectChips, Badge, Button, Card, CardHeader, ChipToggle, Empty, ErrorBox, LabelPill, Segmented, Skeleton } from "@/components/ui";
import { cap, pct, relativeTime } from "@/lib/format";

export default function BatchPage() {
  const { jobId } = useParams();
  return jobId ? <JobView jobId={jobId} /> : <NewJob />;
}

// ------------------------------------------------------------------ upload
function NewJob() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [textCol, setTextCol] = useState("");
  const [dateCol, setDateCol] = useState("");
  const [mode, setMode] = useState<Mode>("ensemble");
  const [analyzers, setAnalyzers] = useState<AnalyzerName[]>(["aspects", "emotion", "irony", "toxicity"]);
  const [drag, setDrag] = useState(false);

  const load = useMutation({
    mutationFn: async (f: File) => ({ f, p: await api.previewFile(f) }),
    onSuccess: ({ f, p }) => {
      setFile(f);
      setPreview(p);
      setTextCol(p.suggested_text_column ?? p.columns[0]);
      setDateCol(p.suggested_date_column ?? "");
    },
  });
  const start = useMutation({
    mutationFn: () => api.uploadBatch(file!, textCol, dateCol || null, mode, analyzers),
    onSuccess: (r) => { qc.invalidateQueries({ queryKey: ["jobs"] }); nav(`/batch/${r.job_id}`); },
  });
  const sample = useMutation({ mutationFn: api.sampleFile, onSuccess: (f) => load.mutate(f) });
  const location = useLocation();
  useEffect(() => {
    if ((location.state as { sample?: boolean } | null)?.sample) {
      nav(location.pathname, { replace: true, state: null }); // consume, so a refresh does not re-trigger
      sample.mutate();
    }
  }, []);

  const toggle = (a: AnalyzerName) => setAnalyzers((xs) => (xs.includes(a) ? xs.filter((x) => x !== a) : [...xs, a]));

  return (
    <>
      <PageHeader title="Batch insights"
        subtitle="Upload a CSV/TSV/JSON/TXT of posts or reviews. Processing runs as a background job with batched inference, then you get a full analytics dashboard and an annotated export." />
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          <Card className="p-5">
            <label
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) load.mutate(f); }}
              className={clsx("flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors",
                drag ? "border-accent bg-accent-soft" : "border-line-strong hover:border-accent/60")}>
              {load.isPending ? <Loader2 className="size-8 animate-spin text-ink-3" /> : <FileUp className="size-8 text-ink-3" />}
              <div className="mt-3 text-sm font-medium text-ink">{file ? file.name : "Drop a file here or click to browse"}</div>
              <div className="mt-1 text-xs text-ink-3">.csv, .tsv, .json, .txt · up to 2,000 rows</div>
              <input type="file" className="hidden" accept=".csv,.tsv,.json,.txt" onChange={(e) => { const f = e.target.files?.[0]; if (f) load.mutate(f); }} />
            </label>
            <div className="mt-3 flex items-center justify-center gap-2 text-xs text-ink-3">
              No data handy?
              <button className="font-medium text-accent hover:underline" onClick={() => sample.mutate()}>Load the demo dataset</button>
              (synthetic app reviews across a buggy release)
            </div>
          </Card>
          {(load.isError || start.isError) && <ErrorBox error={load.error ?? start.error} />}

          {preview && (
            <Card className="fade-up">
              <CardHeader title="Configure" icon={<FileSpreadsheet className="size-4" />} subtitle={`${preview.rows.toLocaleString()} rows · ${preview.columns.length} columns`} />
              <div className="space-y-4 px-5 pb-5">
                <div className="grid gap-3 sm:grid-cols-2">
                  <Select label="Text column" value={textCol} onChange={setTextCol} options={preview.columns} />
                  <Select label="Date column (optional, enables trends)" value={dateCol} onChange={setDateCol} options={["", ...preview.columns]} />
                </div>
                <div className="flex flex-wrap items-center gap-4">
                  <Segmented<Mode> value={mode} onChange={setMode} options={[{ value: "ensemble", label: "Ensemble (3 models)" }, { value: "fast", label: "Fast" }]} />
                  <div className="flex gap-1.5">
                    {(["aspects", "emotion", "irony", "toxicity"] as AnalyzerName[]).map((a) => (
                      <ChipToggle key={a} active={analyzers.includes(a)} onClick={() => toggle(a)}>{cap(a)}</ChipToggle>
                    ))}
                  </div>
                </div>
                <div className="overflow-x-auto rounded-lg border border-line">
                  <table className="w-full text-xs">
                    <thead className="bg-surface-2 text-left text-ink-3">
                      <tr>{preview.columns.map((c) => <th key={c} className={clsx("px-3 py-2 font-medium", c === textCol && "text-accent")}>{c}</th>)}</tr>
                    </thead>
                    <tbody>
                      {preview.sample.map((row, i) => (
                        <tr key={i} className="border-t border-line">
                          {preview.columns.map((c) => <td key={c} className="max-w-xs truncate px-3 py-2 text-ink-2">{String(row[c] ?? "")}</td>)}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="flex justify-end">
                  <Button onClick={() => start.mutate()} loading={start.isPending} disabled={!textCol}><Play className="size-4" />Run analysis</Button>
                </div>
              </div>
            </Card>
          )}
        </div>
        <PastJobs />
      </div>
    </>
  );
}

function Select({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs text-ink-3">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg border border-line bg-surface-2 px-3 py-2 text-sm text-ink focus:border-accent focus:outline-none">
        {options.map((o) => <option key={o} value={o}>{o || "None"}</option>)}
      </select>
    </label>
  );
}

function PastJobs() {
  const qc = useQueryClient();
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 5000 });
  const del = useMutation({ mutationFn: api.deleteJob, onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }) });
  return (
    <Card className="self-start">
      <CardHeader title="Recent jobs" />
      <ul className="px-3 pb-3">
        {jobs.data?.length === 0 && <li className="px-2 pb-2 text-sm text-ink-3">No jobs yet.</li>}
        {jobs.data?.map((j) => (
          <li key={j.id} className="group flex items-center gap-2 rounded-lg px-2 py-2 hover:bg-surface-2">
            <Link to={`/batch/${j.id}`} className="min-w-0 flex-1">
              <div className="truncate text-sm text-ink">{j.name}</div>
              <div className="text-xs text-ink-3">{j.total} rows · {relativeTime(j.created_at)}</div>
            </Link>
            <StatusBadge status={j.status} />
            <button aria-label="Delete job" className="hidden text-ink-3 hover:text-critical group-hover:block" onClick={() => del.mutate(j.id)}><Trash2 className="size-3.5" /></button>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function StatusBadge({ status }: { status: string }) {
  return <Badge tone={status === "failed" ? "critical" : status === "completed" ? "default" : "accent"}>{status}</Badge>;
}

// ----------------------------------------------------------------- results
function JobView({ jobId }: { jobId: string }) {
  const status = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.job(jobId),
    // Poll every second while the job runs; stop once it is finished.
    refetchInterval: (q) => (q.state.data && ["completed", "failed"].includes(q.state.data.status) ? false : 1000),
  });
  const done = status.data?.status === "completed";
  const results = useQuery({ queryKey: ["jobResults", jobId], queryFn: () => api.jobResults(jobId), enabled: done, staleTime: Infinity });

  const job = status.data;
  return (
    <>
      <PageHeader title={job?.name ?? "Batch job"} subtitle={job ? `${job.total} rows · started ${relativeTime(job.created_at)}` : "Loading…"}
        action={
          <div className="flex gap-2">
            <Link to="/batch"><Button variant="secondary">New batch</Button></Link>
            {done && <a href={api.exportUrl(jobId)}><Button><Download className="size-4" />Export CSV</Button></a>}
          </div>
        } />
      {status.isError && <ErrorBox error={status.error} />}
      {job && !done && job.status !== "failed" && (
        <Card className="p-6">
          <div className="mb-2 flex justify-between text-sm"><span className="text-ink">{job.status === "queued" ? "Queued…" : "Analysing posts…"}</span>
            <span className="tabular text-ink-2">{job.processed} / {job.total}</span></div>
          <div className="h-2 rounded-full bg-surface-3"><div className="h-full rounded-full bg-accent transition-all" style={{ width: pct(job.total ? job.processed / job.total : 0, 1) }} /></div>
          <p className="mt-3 text-xs text-ink-3">Batched inference in chunks of 32 posts. Topic discovery and driver analysis run once all posts are scored.</p>
        </Card>
      )}
      {job?.status === "failed" && <ErrorBox error={job.error ?? "Job failed"} />}
      {done && !results.data && <Skeleton className="h-96" />}
      {results.data && (
        <div className="space-y-4">
          <Insights summary={results.data.summary} />
          <RowsTable rows={results.data.rows} />
        </div>
      )}
    </>
  );
}

function RowsTable({ rows }: { rows: BatchRow[] }) {
  const [label, setLabel] = useState<Label | "all">("all");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const PAGE = 15;
  const filtered = useMemo(() => rows.filter((r) => (label === "all" || r.label === label) && r.text.toLowerCase().includes(q.toLowerCase())), [rows, label, q]);
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE));
  const visible = filtered.slice(page * PAGE, page * PAGE + PAGE);
  return (
    <Card>
      <CardHeader title="Annotated rows" subtitle={`${filtered.length} of ${rows.length}`} action={
        <div className="flex items-center gap-2">
          <input value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} placeholder="Search…"
            className="w-40 rounded-lg border border-line bg-surface-2 px-2.5 py-1 text-xs text-ink focus:border-accent focus:outline-none" />
          <Segmented<Label | "all"> value={label} onChange={(v) => { setLabel(v); setPage(0); }}
            options={[{ value: "all", label: "All" }, { value: "positive", label: "Pos" }, { value: "neutral", label: "Neu" }, { value: "negative", label: "Neg" }]} />
        </div>
      } />
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-y border-line bg-surface-2 text-left text-xs text-ink-3">
            <tr><th className="px-5 py-2 font-medium">Text</th><th className="px-3 py-2 font-medium">Sentiment</th><th className="px-3 py-2 font-medium">Emotion</th><th className="px-3 py-2 font-medium">Aspects</th><th className="px-3 py-2 font-medium">Flags</th></tr>
          </thead>
          <tbody>
            {visible.map((r) => (
              <tr key={r.index} className="border-b border-line align-top">
                <td className="max-w-xl px-5 py-2.5 text-ink-2">{r.text}</td>
                <td className="whitespace-nowrap px-3 py-2.5"><LabelPill label={r.label} value={r.confidence} /></td>
                <td className="px-3 py-2.5 text-xs text-ink-2">{r.emotion ? cap(r.emotion) : "–"}</td>
                <td className="px-3 py-2.5"><AspectChips aspects={r.aspects} /></td>
                <td className="px-3 py-2.5"><div className="flex gap-1">{r.is_ironic && <Badge tone="warning">ironic</Badge>}{r.is_toxic && <Badge tone="critical">toxic</Badge>}</div></td>
              </tr>
            ))}
          </tbody>
        </table>
        {filtered.length === 0 && <div className="p-6"><Empty icon={<FileSpreadsheet className="size-6" />} title="No rows match" /></div>}
      </div>
      <div className="flex items-center justify-end gap-2 px-5 py-3 text-xs text-ink-3">
        <Button variant="ghost" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</Button>
        <span className="tabular">{page + 1} / {pages}</span>
        <Button variant="ghost" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</Button>
      </div>
    </Card>
  );
}
