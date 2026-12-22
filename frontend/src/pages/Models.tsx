import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { AlertTriangle, Cpu, FlaskConical, Gauge, Rocket, ShieldAlert, Timer, Trophy } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/api/client";
import type { Benchmark, Metrics } from "@/api/types";
import { ChartTooltip, tooltipCursor } from "@/components/charts";
import { PageHeader } from "@/components/Layout";
import { Badge, Button, Card, CardHeader, Empty, Legend, ProbBar, Skeleton, Stat } from "@/components/ui";
import { SENTIMENT_COLOR, cap, compact, pct } from "@/lib/format";

const BASELINE = "twitter-roberta (baseline)";

export default function ModelsPage() {
  const bench = useQuery({ queryKey: ["benchmark"], queryFn: api.benchmark, retry: false });
  return (
    <>
      <PageHeader title="Model lab"
        subtitle="How accurate is it, really? Every number comes from the 12,284-tweet TweetEval test split, with significance from a paired bootstrap. The contamination and label-shift checks show what went wrong and what was done about it." />
      {bench.isPending && <Skeleton className="h-96" />}
      {bench.isError && (
        <Empty icon={<FlaskConical className="size-8" />} title="No benchmark artifact yet">
          Run <code className="font-mono text-xs">python -m ml.collect_predictions && python -m ml.train_stacker</code> in <code className="font-mono text-xs">backend/</code>.
        </Empty>
      )}
      {bench.data && <BenchmarkView b={bench.data} />}
      <div className="mt-4 grid gap-4 xl:grid-cols-5">
        <Registry />
        <Latency />
      </div>
    </>
  );
}

const signedPts = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(2)} pts`;

type AblationBar = { name: string; delta: number; fill: string; faded: boolean };

function BenchmarkView({ b }: { b: Benchmark }) {
  const base = b.results[BASELINE];
  const served = b.results[b.served];
  const imp = b.improvement_vs_baseline;
  const boot = imp.bootstrap_macro_f1;
  const p = boot.p_value_one_sided;
  const rows = Object.entries(b.results);

  // Reference bars (baseline, served) first, then every stacker variant.
  const ablation: AblationBar[] = [
    { name: `${b.served} (served)`, delta: (served.macro_f1 - base.macro_f1) * 100, fill: "var(--s1)", faded: false },
    ...b.ablations.map((a) => ({
      name: `stacker: ${a.groups.join(" + ")}${a.contaminated ? " ⚠" : ""}`,
      delta: (a.test.macro_f1 - base.macro_f1) * 100,
      fill: a.groups.join() === b.selected_stacker.groups.join() ? "var(--ink-2)" : "var(--ink-3)",
      faded: a.contaminated,
    })),
  ];
  const xMax = Math.ceil(Math.max(...ablation.map((a) => Math.abs(a.delta))) * 2) / 2 + 0.5;
  const perClass = b.labels.map((l) => ({ name: cap(l), baseline: base.per_class[l].f1 * 100, ensemble: served.per_class[l].f1 * 100 }));

  return (
    <div className="space-y-4 fade-up">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Macro-F1 (test)" value={pct(served.macro_f1, 1)} hint={`${signedPts(imp.macro_f1)} vs single model`} tone={imp.macro_f1 > 0 ? "good" : "bad"} />
        <Stat label="Official macro-recall" value={pct(served.macro_recall, 1)} hint={signedPts(imp.macro_recall)} tone={imp.macro_recall > 0 ? "good" : "bad"} />
        <Stat label="Calibration error (ECE)" value={served.ece.toFixed(3)}
          hint={`was ${base.ece.toFixed(3)}: ${Math.round((1 - served.ece / base.ece) * 100)}% lower`} tone={imp.ece < 0 ? "good" : "bad"} />
        <Stat label="95% CI of F1 gain" value={<span className="whitespace-nowrap">{signedPts(boot.ci95[0]).replace(" pts", "")} to {signedPts(boot.ci95[1]).replace(" pts", "")}<span className="ml-1 text-base font-medium text-ink-3">pts</span></span>}
          hint={`paired bootstrap, p ${p <= 0.001 ? "≤ 0.001" : "≈ " + p.toFixed(3)}`} tone={boot.ci95[0] > 0 ? "good" : undefined} />
      </div>

      <Card>
        <CardHeader title="Results on TweetEval test" icon={<Trophy className="size-4" />}
          subtitle={`${b.dataset} · ${b.splits.n_test.toLocaleString()} test tweets · served: ${b.served}`} />
        <div className="overflow-x-auto px-5 pb-5">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-3">
              <tr><th className="py-2 font-medium">Model</th>{["Accuracy", "Macro-F1", "Macro-recall*", "Log-loss", "ECE"].map((h) => <th key={h} className="py-2 text-right font-medium">{h}</th>)}</tr>
            </thead>
            <tbody className="tabular">
              {rows.map(([name, m]) => (
                <tr key={name} className={clsx("border-t border-line", name === b.served && "font-medium")}>
                  <td className="py-2 text-ink"><span className="mr-2">{name}</span>{name === b.served && <Badge tone="accent">served</Badge>}</td>
                  <MetricCells m={m} best={served} />
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-ink-3">*Macro-averaged recall is the official TweetEval sentiment metric. ECE = expected calibration error (15 bins); log-loss and ECE: lower is better.</p>
        </div>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Contamination check" icon={<ShieldAlert className="size-4" />}
            subtitle="Validation − test accuracy. About 5 pts is the label shift every model shares; BERTweet's extra ~6 pts means it trained on the validation tweets, so validation cannot fit a combiner that uses it." />
          <div className="px-5 pb-5">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-ink-3">
                <tr><th className="py-1.5 font-medium">Model</th><th className="py-1.5 text-right font-medium">Validation</th><th className="py-1.5 text-right font-medium">Test</th><th className="py-1.5 text-right font-medium">Gap</th><th /></tr>
              </thead>
              <tbody className="tabular">
                {Object.entries(b.contamination).map(([name, r]) => (
                  <tr key={name} className="border-t border-line">
                    <td className="py-2 text-ink">{name}</td>
                    <td className="py-2 text-right text-ink-2">{pct(r.val_accuracy, 1)}</td>
                    <td className="py-2 text-right text-ink-2">{pct(r.test_accuracy, 1)}</td>
                    <td className="py-2 text-right text-ink">+{(r.gap * 100).toFixed(1)} pts</td>
                    <td className="py-2 pl-3 text-right">{r.contaminated && <Badge tone="warning" icon={<AlertTriangle className="size-3" />}>leaked</Badge>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        {b.class_distribution && (
          <Card>
            <CardHeader title="Label shift between splits"
              subtitle="Test has twice the negative share and half the positive share of validation. A combiner fit on validation absorbs the wrong class priors; a parameter-free mean does not."
              action={<Legend items={b.labels.map((l) => ({ label: cap(l), color: SENTIMENT_COLOR[l] }))} />} />
            <div className="space-y-4 px-5 pb-5">
              {(["validation", "test"] as const).map((split) => (
                <div key={split} className="grid grid-cols-[80px_1fr] items-center gap-3 text-xs">
                  <span className="text-ink-2">{cap(split)}</span>
                  <ProbBar probs={b.class_distribution![split]} height={14} showLabels />
                </div>
              ))}
            </div>
          </Card>
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Ablation: combiners compared" icon={<FlaskConical className="size-4" />}
            subtitle="Change in test macro-F1 vs the single model (points). Stacker variants were selected by 5-fold CV on validation; blue = served, dark gray = best clean stacker, ⚠ faded = uses the leaked model (excluded from selection)." />
          <div className="px-3 pb-3">
            <ResponsiveContainer width="100%" height={340}>
              <BarChart data={ablation} layout="vertical" margin={{ left: 8, right: 44, top: 4, bottom: 4 }}>
                <CartesianGrid horizontal={false} />
                <XAxis type="number" domain={[-xMax, xMax]} tickLine={false} axisLine={false} tickFormatter={(v) => (v > 0 ? `+${v}` : String(v))} />
                <YAxis type="category" dataKey="name" width={250} tickLine={false} axisLine={false} tick={{ fontSize: 10 }} />
                <ReferenceLine x={0} stroke="var(--axis)" />
                <Tooltip cursor={tooltipCursor} content={<ChartTooltip format={(v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pts`} />} />
                <Bar dataKey="delta" name="Δ macro-F1" radius={4} maxBarSize={14}>
                  {ablation.map((a, i) => <Cell key={i} fill={a.fill} fillOpacity={a.faded ? 0.45 : 1} />)}
                  <LabelList dataKey="delta" position="right" formatter={(v) => `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}`} style={{ fill: "var(--ink-2)", fontSize: 11 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <CardHeader title="Per-class F1" subtitle="Where the gain comes from"
            action={<Legend items={[{ label: "Single model", color: "var(--s2)" }, { label: cap(b.served), color: "var(--s1)" }]} />} />
          <div className="px-3 pb-3">
            <ResponsiveContainer width="100%" height={340}>
              <BarChart data={perClass} margin={{ left: 0, right: 8, top: 16, bottom: 0 }} barGap={2}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="name" tickLine={false} axisLine={false} />
                <YAxis domain={[50, 80]} ticks={[50, 60, 70, 80]} tickLine={false} axisLine={false} width={32} allowDataOverflow />
                <Tooltip cursor={tooltipCursor} content={<ChartTooltip format={(v) => `${v.toFixed(1)}%`} />} />
                <Bar dataKey="baseline" name="single model" fill="var(--s2)" radius={[4, 4, 0, 0]} maxBarSize={36} />
                <Bar dataKey="ensemble" name={b.served} fill="var(--s1)" radius={[4, 4, 0, 0]} maxBarSize={36} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <Confusion title="Confusion matrix: single model" m={base} labels={b.labels} />
        <Confusion title={`Confusion matrix: ${b.served}`} m={served} labels={b.labels} />
      </div>
    </div>
  );
}

function MetricCells({ m, best }: { m: Metrics; best: Metrics }) {
  const cells: [number, boolean][] = [
    [m.accuracy, false], [m.macro_f1, false], [m.macro_recall, false], [m.log_loss, true], [m.ece, true],
  ];
  const refs = [best.accuracy, best.macro_f1, best.macro_recall, best.log_loss, best.ece];
  return <>{cells.map(([v, lowerBetter], i) => (
    <td key={i} className={clsx("py-2 text-right", v === refs[i] ? "text-ink" : "text-ink-2")}>{lowerBetter ? v.toFixed(3) : pct(v, 1)}</td>
  ))}</>;
}

/** Row-normalised confusion heatmap on a single-hue (sequential blue) ramp. */
function Confusion({ title, m, labels }: { title: string; m: Metrics; labels: string[] }) {
  return (
    <Card>
      <CardHeader title={title} subtitle="Rows = true label, columns = predicted; cell = share of the row" />
      <div className="px-5 pb-5">
        <div className="grid grid-cols-[80px_repeat(3,1fr)] gap-[2px] text-xs">
          <div />
          {labels.map((l) => <div key={l} className="pb-1 text-center text-ink-3">{cap(l)}</div>)}
          {m.confusion_matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return [
              <div key={`l${i}`} className="flex items-center text-ink-3">{cap(labels[i])}</div>,
              ...row.map((v, j) => {
                const share = v / total;
                return (
                  <div key={`${i}${j}`} title={`${v.toLocaleString()} tweets`}
                    className="flex h-14 flex-col items-center justify-center rounded-[4px]"
                    style={{ background: `color-mix(in oklab, var(--s1) ${Math.round(share * 90 + 4)}%, var(--surface-2))` }}>
                    <span className={clsx("tabular text-sm font-medium", share > 0.45 ? "text-white" : "text-ink")}>{pct(share)}</span>
                    <span className={clsx("tabular text-[10px]", share > 0.45 ? "text-white/80" : "text-ink-3")}>{compact(v)}</span>
                  </div>
                );
              }),
            ];
          })}
        </div>
      </div>
    </Card>
  );
}

function Registry() {
  const qc = useQueryClient();
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, refetchInterval: 5000 });
  const warm = useMutation({ mutationFn: api.warmup, onSuccess: () => setTimeout(() => qc.invalidateQueries({ queryKey: ["models"] }), 2000) });
  return (
    <Card className="xl:col-span-3">
      <CardHeader title="Model registry" icon={<Cpu className="size-4" />} subtitle="Lazy-loaded on first use. Warm up to load everything now"
        action={<Button variant="secondary" onClick={() => warm.mutate()} loading={warm.isPending}><Rocket className="size-4" />Warm up</Button>} />
      <ul className="divide-y divide-line border-t border-line">
        {models.data?.map((m) => (
          <li key={m.key} className="grid gap-1 px-5 py-3 sm:grid-cols-[1fr_auto]">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className={clsx("size-2 rounded-full", m.loaded ? "bg-good" : "bg-surface-3")} title={m.loaded ? "loaded" : "not loaded"} />
                <span className="text-sm font-medium text-ink">{m.key}</span>
                <Badge>{m.task.replace("_", "-")}</Badge>
              </div>
              <a href={`https://huggingface.co/${m.model_id}`} target="_blank" rel="noreferrer noopener" className="mt-0.5 block truncate font-mono text-xs text-accent hover:underline">{m.model_id}</a>
              <p className="mt-0.5 text-xs text-ink-3">{m.description}. Trained on {m.trained_on}</p>
            </div>
            <div className="tabular text-right text-xs text-ink-2 sm:w-36">
              {m.loaded ? <>
                <div>{m.parameters_m}M params</div>
                <div>loaded in {m.load_seconds}s</div>
                <div>{m.avg_ms_per_item !== null ? `${m.avg_ms_per_item} ms/item` : "unused"} · {compact(m.items_processed)} items</div>
              </> : <span className="text-ink-3">not loaded</span>}
            </div>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function Latency() {
  const metrics = useQuery({ queryKey: ["metrics"], queryFn: api.metrics, refetchInterval: 5000 });
  const health = useQuery({ queryKey: ["health"], queryFn: api.health });
  const m = metrics.data;
  return (
    <Card className="self-start xl:col-span-2">
      <CardHeader title="Live API latency" icon={<Timer className="size-4" />} subtitle="Rolling window of the last 500 requests" />
      <div className="space-y-4 px-5 pb-5">
        {health.data && (
          <div className="grid grid-cols-3 gap-2 text-xs">
            {[["Device", health.data.device.toUpperCase()], ["Torch", health.data.torch], ["Python", health.data.python]].map(([k, v]) => (
              <div key={k} className="rounded-lg bg-surface-2 px-2.5 py-2"><div className="text-ink-3">{k}</div><div className="truncate text-ink">{v}</div></div>
            ))}
          </div>
        )}
        {!m?.routes.length ? <p className="text-sm text-ink-3">No traffic yet.</p> : (
          <table className="w-full text-xs">
            <thead className="text-left text-ink-3"><tr><th className="pb-1.5 font-medium">Route</th><th className="pb-1.5 text-right font-medium">n</th><th className="pb-1.5 text-right font-medium">p50</th><th className="pb-1.5 text-right font-medium">p95</th></tr></thead>
            <tbody className="tabular">
              {m.routes.map((r) => (
                <tr key={r.route} className="border-t border-line">
                  <td className="py-1.5 font-mono text-ink-2">{r.route}</td>
                  <td className="py-1.5 text-right text-ink-2">{r.count}</td>
                  <td className="py-1.5 text-right text-ink">{r.p50.toFixed(0)} ms</td>
                  <td className="py-1.5 text-right text-ink">{r.p95.toFixed(0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {m && Object.keys(m.predictions).length > 0 && (
          <div className="flex items-center gap-2 text-xs text-ink-3"><Gauge className="size-3.5" />
            {Object.entries(m.predictions).map(([k, v]) => `${v} ${k}`).join(" · ")} predictions since start
          </div>
        )}
      </div>
    </Card>
  );
}
