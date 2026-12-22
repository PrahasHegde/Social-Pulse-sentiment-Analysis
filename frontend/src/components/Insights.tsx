import clsx from "clsx";
import { AlertCircle, Compass, Flame, LineChart as LineIcon, Sparkles, Tags, ThumbsDown, ThumbsUp } from "lucide-react";
import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import type { Label, Summary } from "@/api/types";
import { ChartTooltip, SentimentStackBars, tooltipCursor } from "@/components/charts";
import { Card, CardHeader, LabelPill, Legend, Meter, ProbBar, Stat } from "@/components/ui";
import { LABELS, SENTIMENT_COLOR, cap, pct, signed } from "@/lib/format";

const SENTIMENT_LEGEND = LABELS.map((l) => ({ label: cap(l), color: SENTIMENT_COLOR[l] }));

export function Insights({ summary }: { summary: Summary }) {
  const s = summary;
  const probs = { negative: s.counts.negative / s.total, neutral: s.counts.neutral / s.total, positive: s.counts.positive / s.total };
  return (
    <div className="space-y-4 fade-up">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Stat label="Posts analysed" value={s.total.toLocaleString()} />
        <Stat label="Net sentiment" value={signed(s.net_sentiment, 1)} hint="% positive − % negative" tone={s.net_sentiment >= 0 ? "good" : "bad"} />
        <Stat label="Avg. confidence" value={pct(s.avg_confidence, 1)} />
        {s.mixed_rate !== undefined && <Stat label="Mixed opinions" value={pct(s.mixed_rate, 1)} hint="aspects disagree" />}
        {s.irony_rate !== undefined && <Stat label="Sarcasm flagged" value={pct(s.irony_rate, 1)} hint="high-precision rule" />}
        {s.toxicity_rate !== undefined && <Stat label="Toxic" value={pct(s.toxicity_rate, 1)} />}
      </div>

      <Card>
        <CardHeader title="Sentiment distribution" action={<Legend items={SENTIMENT_LEGEND} />} />
        <div className="px-5 pb-5">
          <ProbBar probs={probs} height={18} />
          <div className="mt-2 grid grid-cols-3 text-sm">
            {LABELS.map((l) => (
              <div key={l} className={clsx(l === "neutral" && "text-center", l === "positive" && "text-right")}>
                <span className="tabular font-medium text-ink">{s.counts[l]}</span> <span className="text-ink-3">{l} ({pct(probs[l])})</span>
              </div>
            ))}
          </div>
        </div>
      </Card>

      {s.trend && s.trend.length > 1 && <TrendCharts trend={s.trend} />}

      <div className="grid gap-4 lg:grid-cols-2">
        {s.aspects && s.aspects.length > 0 && (
          <Card>
            <CardHeader title="Aspect × sentiment" icon={<Tags className="size-4" />} subtitle="Which parts of the experience drive opinion" action={<Legend items={SENTIMENT_LEGEND} />} />
            <div className="px-3 pb-3"><SentimentStackBars data={s.aspects.slice(0, 10).map((a) => ({ ...a, name: a.category }))} /></div>
          </Card>
        )}
        {s.emotions && (
          <Card>
            <CardHeader title="Emotion mix" icon={<Sparkles className="size-4" />} subtitle="Mean Ekman intensity and most frequent fine-grained emotions" />
            <div className="grid gap-5 px-5 pb-5 sm:grid-cols-2">
              <div className="space-y-2.5">
                {Object.entries(s.emotions).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                  <Meter key={k} label={cap(k)} value={v} color="var(--s7)" />
                ))}
              </div>
              <div className="space-y-1.5">
                {s.top_emotions?.map((e) => (
                  <div key={e.label} className="flex justify-between text-xs"><span className="text-ink-2">{cap(e.label)}</span><span className="tabular text-ink">{e.count} posts</span></div>
                ))}
              </div>
            </div>
          </Card>
        )}
      </div>

      {s.topics && <TopicMap topics={s.topics} />}

      <div className="grid gap-4 lg:grid-cols-2">
        <Drivers title="What drives negativity" icon={<ThumbsDown className="size-4" />} items={s.drivers.negative} side="negative" />
        <Drivers title="What drives positivity" icon={<ThumbsUp className="size-4" />} items={s.drivers.positive} side="positive" />
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <PostList title="Most negative" icon={<Flame className="size-4" />} posts={s.most_negative} />
        <PostList title="Most positive" icon={<ThumbsUp className="size-4" />} posts={s.most_positive} />
        <PostList title="Needs human review" icon={<AlertCircle className="size-4" />} posts={s.needs_review}
          subtitle="Lowest-confidence predictions; labelling these first improves the model fastest (uncertainty sampling)" />
      </div>
    </div>
  );
}

function TrendCharts({ trend }: { trend: NonNullable<Summary["trend"]> }) {
  const data = trend.map((t) => ({ ...t, name: new Date(t.bucket).toLocaleDateString(undefined, { month: "short", day: "numeric" }) }));
  return (
    <div className="grid gap-4 lg:grid-cols-5">
      <Card className="lg:col-span-3">
        <CardHeader title="Volume over time" icon={<LineIcon className="size-4" />} subtitle="Posts per period by sentiment" action={<Legend items={SENTIMENT_LEGEND} />} />
        <div className="px-3 pb-3">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={data} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="name" tickLine={false} axisLine={false} minTickGap={16} />
              <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={32} />
              <Tooltip cursor={tooltipCursor} content={<ChartTooltip />} />
              {LABELS.map((l, i) => (
                <Bar key={l} dataKey={l} name={l} stackId="t" fill={SENTIMENT_COLOR[l]} stroke="var(--surface)" strokeWidth={2}
                  radius={i === 2 ? [4, 4, 0, 0] : 0} maxBarSize={36} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
      <Card className="lg:col-span-2">
        <CardHeader title="Net sentiment trend" subtitle="% positive − % negative per period" />
        <div className="px-3 pb-3">
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={data} margin={{ left: 0, right: 12, top: 8, bottom: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="name" tickLine={false} axisLine={false} minTickGap={16} />
              <YAxis domain={[-100, 100]} tickLine={false} axisLine={false} width={36} />
              <ReferenceLine y={0} stroke="var(--axis)" />
              <Tooltip content={<ChartTooltip format={(v) => signed(v, 1)} />} cursor={{ stroke: "var(--axis)" }} />
              <Line dataKey="net_sentiment" name="net sentiment" stroke="var(--ink-2)" strokeWidth={2}
                dot={{ r: 4, fill: "var(--ink-2)", stroke: "var(--surface)", strokeWidth: 2 }} activeDot={{ r: 6 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}

function TopicMap({ topics }: { topics: NonNullable<Summary["topics"]> }) {
  const [active, setActive] = useState<number | null>(null);
  const byLabel = (l: Label) => topics.points.filter((p) => p.label === l && (active === null || p.topic === active));
  const dimmed = active === null ? [] : topics.points.filter((p) => p.topic !== active);
  return (
    <Card>
      <CardHeader title={`Discovered topics (${topics.k})`} icon={<Compass className="size-4" />}
        subtitle="MiniLM embeddings → K-Means (k by silhouette) → c-TF-IDF labels. Map is a 2-D PCA projection; click a topic to isolate it."
        action={<Legend items={SENTIMENT_LEGEND} />} />
      <div className="grid gap-4 px-5 pb-5 lg:grid-cols-5">
        <div className="lg:col-span-2">
          <ResponsiveContainer width="100%" height={320}>
            <ScatterChart margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="x" tick={false} axisLine={false} tickLine={false} name="PC1" />
              <YAxis type="number" dataKey="y" tick={false} axisLine={false} tickLine={false} width={8} name="PC2" />
              <ZAxis range={[64, 64]} />
              <Tooltip content={({ active: a, payload }) => {
                const p = payload?.[0]?.payload as { topic: number; label: Label } | undefined;
                if (!a || !p) return null;
                const t = topics.topics.find((x) => x.id === p.topic);
                return <div className="rounded-lg border border-line-strong bg-surface px-3 py-2 text-xs shadow-xl"><div className="font-medium text-ink">{t?.label}</div><div className="text-ink-2">{cap(p.label)}</div></div>;
              }} />
              {dimmed.length > 0 && <Scatter data={dimmed} fill="var(--surface-3)" />}
              {LABELS.map((l) => <Scatter key={l} data={byLabel(l)} fill={SENTIMENT_COLOR[l]} stroke="var(--surface)" strokeWidth={1.5} />)}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
        <div className="grid content-start gap-2 sm:grid-cols-2 lg:col-span-3">
          {topics.topics.map((t) => {
            const total = t.size || 1;
            return (
              <button key={t.id} onClick={() => setActive(active === t.id ? null : t.id)}
                className={clsx("rounded-lg border p-3 text-left transition-colors",
                  active === t.id ? "border-accent bg-accent-soft" : "border-line hover:border-line-strong")}>
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-sm font-medium text-ink">{t.label}</span>
                  <span className="tabular shrink-0 text-xs text-ink-3">{t.size} posts · NSS {signed(t.net_sentiment, 0)}</span>
                </div>
                <div className="mt-2"><ProbBar height={6} probs={{ negative: t.sentiment.negative / total, neutral: t.sentiment.neutral / total, positive: t.sentiment.positive / total }} /></div>
                <p className="mt-2 line-clamp-2 text-xs text-ink-3">“{t.examples[0]}”</p>
              </button>
            );
          })}
        </div>
      </div>
    </Card>
  );
}

function Drivers({ title, icon, items, side }: { title: string; icon: React.ReactNode; items: Summary["drivers"]["negative"]; side: Label }) {
  const max = Math.max(...items.map((i) => Math.abs(i.z)), 1);
  return (
    <Card>
      <CardHeader title={title} icon={icon} subtitle="Weighted log-odds with informative Dirichlet prior (z-score)" />
      <div className="space-y-1.5 px-5 pb-5">
        {items.length === 0 && <p className="text-sm text-ink-3">Not enough {side} posts to compare.</p>}
        {items.slice(0, 10).map((d) => (
          <div key={d.term} className="grid grid-cols-[110px_1fr_70px] items-center gap-3 text-xs">
            <span className="truncate font-mono text-ink">{d.term}</span>
            <div className="h-2 rounded-r-[4px]" style={{ width: `${(Math.abs(d.z) / max) * 100}%`, background: SENTIMENT_COLOR[side] }} />
            <span className="tabular text-right text-ink-3">z {Math.abs(d.z).toFixed(1)} · {side === "negative" ? d.negative_docs : d.positive_docs}</span>
          </div>
        ))}
      </div>
    </Card>
  );
}

function PostList({ title, icon, posts, subtitle }: { title: string; icon: React.ReactNode; posts: Summary["most_negative"]; subtitle?: string }) {
  return (
    <Card>
      <CardHeader title={title} icon={icon} subtitle={subtitle} />
      <ul className="space-y-2 px-5 pb-5">
        {posts.map((p) => (
          <li key={p.index} className="rounded-lg bg-surface-2 p-2.5 text-xs leading-relaxed text-ink-2">
            <div className="mb-1"><LabelPill label={p.label} /></div>
            {p.text}
          </li>
        ))}
      </ul>
    </Card>
  );
}
