import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import {
  ArrowRight, ArrowUpRight, Brain, CheckCircle2, Columns2, Database, FlaskConical, History, Languages, Loader2, Radio, ScanText,
  Sparkles, Tags, Target, Wand2, XCircle,
} from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { api } from "@/api/client";
import { ChartTooltip } from "@/components/charts";
import { Button, Card, CardHeader, Empty, Kbd, LabelPill, Skeleton, Stat } from "@/components/ui";
import { LABELS, SENTIMENT_COLOR, cap, nss, pct, relativeTime, signed } from "@/lib/format";

function greeting() {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

export default function OverviewPage() {
  const navigate = useNavigate();
  const [text, setText] = useState("");
  const examples = useQuery({ queryKey: ["examples"], queryFn: api.examples, staleTime: Infinity });
  const stats = useQuery({ queryKey: ["history", "stats"], queryFn: api.historyStats });
  const recent = useQuery({ queryKey: ["history", "", "", 0, "recent"], queryFn: () => api.history({ q: "", label: "", limit: 6, offset: 0 }) });
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs });
  const bench = useQuery({ queryKey: ["benchmark"], queryFn: api.benchmark, staleTime: Infinity, retry: false });

  const go = (t: string) => t.trim() && navigate("/analyze", { state: { text: t.trim(), autorun: true } });
  const s = stats.data;
  const served = bench.data ? bench.data.results[bench.data.served] : undefined;
  const completedJobs = jobs.data?.filter((j) => j.status === "completed").length ?? 0;

  return (
    <div className="space-y-6">
      {/* Hero: the fastest path to value is one text box */}
      <Card className="dots relative overflow-hidden">
        <div className="pointer-events-none absolute -right-24 -top-24 size-80 rounded-full bg-accent/15 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-32 left-1/3 size-72 rounded-full bg-pos/10 blur-3xl" />
        <div className="relative grid gap-8 p-6 md:p-8 lg:grid-cols-[1.4fr_1fr] lg:items-center">
          <div>
            <div className="mb-2 text-sm font-medium text-ink-3">{greeting()}</div>
            <h1 className="text-gradient text-[34px] font-semibold leading-[1.1] tracking-[-0.03em] md:text-[42px]">What are people feeling?</h1>
            <p className="mt-3 max-w-xl text-[15px] leading-relaxed text-ink-2">
              Paste a post, review or comment. Eight transformer models read it for sentiment, emotions, sarcasm, toxicity and per-aspect opinions, and show you why.
            </p>
            <div className="mt-6 flex items-center gap-2 rounded-2xl border border-line-strong bg-surface p-1.5 pl-4 shadow-card transition-shadow focus-within:border-accent/50 focus-within:ring-4 focus-within:ring-accent-soft">
              <ScanText className="size-5 shrink-0 text-ink-3" />
              <input value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && go(text)}
                placeholder="The camera is stunning but the battery dies by noon…" maxLength={5000}
                className="h-10 min-w-0 flex-1 bg-transparent text-[15px] text-ink placeholder:text-ink-3 focus:outline-none" />
              <Button size="lg" onClick={() => go(text)} disabled={!text.trim()}><Wand2 className="size-4" /> Analyze</Button>
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <span className="text-xs text-ink-3">Or try</span>
              {examples.data?.slice(0, 5).map((ex) => (
                <button key={ex.title} onClick={() => go(ex.text)}
                  className="rounded-full border border-line bg-surface/70 px-3 py-1 text-xs text-ink-2 transition-colors hover:border-accent/40 hover:text-ink">
                  {ex.title}
                </button>
              ))}
            </div>
          </div>
          <ul className="stagger grid gap-2.5 sm:grid-cols-2 lg:grid-cols-1">
            {[
              { icon: Target, title: "3-model ensemble", body: "73.2% macro-F1 on 12k benchmark tweets" },
              { icon: Tags, title: "Aspect-level opinions", body: "Battery negative, camera positive: not just one label" },
              { icon: Brain, title: "Explainable", body: "Integrated Gradients highlight the words that decided" },
              { icon: Languages, title: "Multilingual", body: "XLM-RoBERTa reads 8+ languages" },
            ].map(({ icon: Icon, title, body }) => (
              <li key={title} className="flex items-start gap-3 rounded-xl border border-line bg-surface/70 p-3 backdrop-blur">
                <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-accent-soft text-accent-ink"><Icon className="size-4" /></span>
                <div><div className="text-sm font-medium text-ink">{title}</div><div className="text-xs leading-relaxed text-ink-3">{body}</div></div>
              </li>
            ))}
          </ul>
        </div>
      </Card>

      {/* KPIs */}
      <div className="stagger grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Analyses saved" icon={<History className="size-4" />} value={s ? s.total : "–"} hint="Single-text analyses in History" />
        <Stat label="Net sentiment" icon={<Sparkles className="size-4" />} value={s && s.total ? signed(nss(s.counts), 1) : "–"}
          tone={s && s.total ? (nss(s.counts) >= 0 ? "good" : "bad") : undefined} hint="% positive − % negative" />
        <Stat label="Datasets analysed" icon={<Database className="size-4" />} value={jobs.data ? completedJobs : "–"} hint={`${jobs.data?.length ?? 0} batch jobs in total`} />
        <Stat label="Ensemble macro-F1" icon={<FlaskConical className="size-4" />} value={served ? pct(served.macro_f1, 1) : "–"}
          tone="good" hint={bench.data ? `${signed(bench.data.improvement_vs_baseline.macro_f1 * 100, 2)} pts vs single model` : "TweetEval test"} />
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        {/* Recent analyses */}
        <Card className="lg:col-span-7">
          <CardHeader title="Recent analyses" icon={<History className="size-4" />} subtitle="Your latest single-text analyses"
            action={<Link to="/history" className="inline-flex items-center gap-1 text-xs font-medium text-accent-ink hover:underline">View all <ArrowRight className="size-3" /></Link>} />
          {recent.isPending ? <div className="space-y-2 px-5 pb-5">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-12" />)}</div>
            : recent.data?.items.length ? (
              <ul className="divide-y divide-line border-t border-line">
                {recent.data.items.map((it) => (
                  <li key={it.id}>
                    <Link to={`/history/${it.id}`} className="flex items-center gap-4 px-5 py-3 transition-colors hover:bg-surface-2">
                      <span className="size-2 shrink-0 rounded-full" style={{ background: SENTIMENT_COLOR[it.label] }} />
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm text-ink">{it.text}</p>
                        <p className="mt-0.5 text-xs text-ink-3">{relativeTime(it.created_at)}{it.dominant_emotion && ` · ${cap(it.dominant_emotion)}`}</p>
                      </div>
                      <LabelPill label={it.label} value={it.confidence} />
                    </Link>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="px-5 pb-5">
                <Empty icon={<ScanText className="size-6" />} title="Nothing analysed yet"
                  action={<Link to="/analyze"><Button variant="secondary">Run your first analysis</Button></Link>}>
                  Every analysis you run is saved here, so you can revisit it later.
                </Empty>
              </div>
            )}
        </Card>

        {/* Sentiment mix */}
        <Card className="lg:col-span-5">
          <CardHeader title="Sentiment mix" icon={<Sparkles className="size-4" />} subtitle="Across everything in History" />
          {s && s.total > 0 ? (
            <div className="px-5 pb-5">
              <div className="relative">
                <ResponsiveContainer width="100%" height={190}>
                  <PieChart>
                    <Pie data={LABELS.map((l) => ({ name: cap(l), value: s.counts[l] ?? 0, color: SENTIMENT_COLOR[l] }))} dataKey="value" nameKey="name"
                      innerRadius={62} outerRadius={84} paddingAngle={2} stroke="var(--surface)" strokeWidth={2} cornerRadius={4}>
                      {LABELS.map((l) => <Cell key={l} fill={SENTIMENT_COLOR[l]} />)}
                    </Pie>
                    <Tooltip content={<ChartTooltip format={(v) => `${v} analyses`} />} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
                  <div><div className="tabular text-2xl font-semibold text-ink">{signed(nss(s.counts), 0)}</div><div className="text-[11px] text-ink-3">net sentiment</div></div>
                </div>
              </div>
              <div className="mt-2 grid grid-cols-3 gap-2">
                {LABELS.map((l) => (
                  <div key={l} className="rounded-xl bg-surface-2 px-3 py-2">
                    <div className="flex items-center gap-1.5 text-[11px] text-ink-3"><span className="size-2 rounded-full" style={{ background: SENTIMENT_COLOR[l] }} />{cap(l)}</div>
                    <div className="tabular text-sm font-semibold text-ink">{s.counts[l] ?? 0} <span className="font-normal text-ink-3">· {pct((s.counts[l] ?? 0) / s.total)}</span></div>
                  </div>
                ))}
              </div>
              {s.emotions.length > 0 && (
                <div className="mt-4">
                  <div className="mb-2 text-xs font-medium text-ink-3">Most frequent emotions</div>
                  <div className="flex flex-wrap gap-1.5">
                    {s.emotions.slice(0, 6).map((e) => (
                      <span key={e.label} className="rounded-full border border-line bg-surface-2 px-2.5 py-0.5 text-xs text-ink-2">{cap(e.label)} <span className="tabular text-ink-3">{e.count}</span></span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="px-5 pb-5 text-sm text-ink-3">The donut fills in once you have saved analyses.</div>
          )}
        </Card>

        {/* Batch jobs */}
        <Card className="lg:col-span-7">
          <CardHeader title="Batch datasets" icon={<Database className="size-4" />} subtitle="CSV uploads processed in the background"
            action={<Link to="/batch" className="inline-flex items-center gap-1 text-xs font-medium text-accent-ink hover:underline">Open Batch <ArrowRight className="size-3" /></Link>} />
          {jobs.data?.length ? (
            <ul className="divide-y divide-line border-t border-line">
              {jobs.data.slice(0, 5).map((j) => (
                <li key={j.id}>
                  <Link to={`/batch/${j.id}`} className="flex items-center gap-4 px-5 py-3 transition-colors hover:bg-surface-2">
                    {j.status === "completed" ? <CheckCircle2 className="size-4 shrink-0 text-good" />
                      : j.status === "failed" ? <XCircle className="size-4 shrink-0 text-critical" />
                        : <Loader2 className="size-4 shrink-0 animate-spin text-accent-ink" />}
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-ink">{j.name}</p>
                      <p className="text-xs text-ink-3">{j.total} rows · {relativeTime(j.created_at)}</p>
                    </div>
                    {j.status === "running" || j.status === "queued" ? (
                      <div className="w-24"><div className="h-1.5 rounded-full bg-surface-3"><div className="h-full rounded-full bg-accent" style={{ width: pct(j.total ? j.processed / j.total : 0) }} /></div></div>
                    ) : <span className={clsx("text-xs", j.status === "failed" ? "text-critical" : "text-ink-3")}>{cap(j.status)}</span>}
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <div className="px-5 pb-5">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed border-line-strong p-4">
                <p className="text-sm text-ink-3">No datasets yet. The demo CSV of 46 app reviews shows the full dashboard in about 10 seconds.</p>
                <Button variant="secondary" onClick={() => navigate("/batch", { state: { sample: true } })}><Database className="size-4" /> Try the demo dataset</Button>
              </div>
            </div>
          )}
        </Card>

        {/* Explore */}
        <div className="stagger grid gap-3 lg:col-span-5">
          {[
            { to: "/compare", icon: Columns2, title: "Compare two texts", body: "Competitor reviews, A/B copy, before vs after a release" },
            { to: "/live", icon: Radio, title: "Analyse live feeds", body: "Pull recent Bluesky or Hacker News posts for any keyword" },
            { to: "/models", icon: FlaskConical, title: "Inspect the models", body: "Benchmark, contamination check, confusion matrices, latency" },
          ].map(({ to, icon: Icon, title, body }) => (
            <Link key={to} to={to} className="group">
              <Card className="flex items-center gap-4 p-4 transition-[border-color,transform] group-hover:-translate-y-0.5 group-hover:border-accent/30">
                <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-accent-soft text-accent-ink"><Icon className="size-5" /></span>
                <div className="min-w-0 flex-1"><div className="text-sm font-semibold text-ink">{title}</div><div className="text-xs text-ink-3">{body}</div></div>
                <ArrowUpRight className="size-4 text-ink-3 transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent-ink" />
              </Card>
            </Link>
          ))}
          <p className="px-1 text-xs text-ink-3">Tip: press <Kbd>Ctrl</Kbd> <Kbd>K</Kbd> anywhere to jump between pages or run an example.</p>
        </div>
      </div>
    </div>
  );
}
