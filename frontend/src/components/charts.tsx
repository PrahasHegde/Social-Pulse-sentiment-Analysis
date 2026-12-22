/**
 * Chart building blocks shared by every page. Conventions:
 * - one y-axis per chart, recessive grid, no chart junk;
 * - bars have 4px rounded data-ends and 2px gaps between stacked segments;
 * - every chart has a hover tooltip, plus a legend whenever there are 2+ series.
 */
import {
  Bar, BarChart, CartesianGrid, Cell, PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { TooltipContentProps } from "recharts";
import type { Label } from "@/api/types";
import { LABELS, SENTIMENT_COLOR, cap } from "@/lib/format";

type Row = Record<string, unknown>;

export function ChartTooltip({ active, payload, label, format, title }:
  Partial<TooltipContentProps<number, string>> & { format?: (v: number, name: string) => string; title?: (label: unknown, row?: Row) => string }) {
  if (!active || !payload?.length) return null;
  const row = payload[0]?.payload as Row | undefined;
  return (
    <div className="rounded-lg border border-line-strong bg-surface px-3 py-2 text-xs shadow-xl">
      {(title || label !== undefined) && <div className="mb-1 font-medium text-ink">{title ? title(label, row) : String(label)}</div>}
      <div className="space-y-0.5">
        {payload.map((p) => (
          <div key={String(p.dataKey ?? p.name)} className="flex items-center justify-between gap-4">
            <span className="inline-flex items-center gap-1.5 text-ink-2">
              <span className="size-2 rounded-full" style={{ background: (p.color as string) || (p.payload as Row)?.fill as string }} />
              {cap(String(p.name))}
            </span>
            <span className="tabular text-ink">{format ? format(Number(p.value), String(p.name)) : Number(p.value).toLocaleString()}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export const tooltipCursor = { fill: "var(--surface-3)", opacity: 0.6 };

/** Stacked horizontal bars, one row per category, segments = sentiment counts. */
export function SentimentStackBars({ data, height }: { data: (Row & Record<Label, number> & { name: string })[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height ?? Math.max(120, data.length * 34 + 30)}>
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16, top: 4, bottom: 4 }} barCategoryGap={8}>
        <CartesianGrid horizontal={false} />
        <XAxis type="number" allowDecimals={false} tickLine={false} axisLine={false} />
        <YAxis type="category" dataKey="name" width={140} tickLine={false} axisLine={false} />
        <Tooltip cursor={tooltipCursor} content={<ChartTooltip />} />
        {LABELS.map((l, i) => (
          <Bar key={l} dataKey={l} name={l} stackId="s" fill={SENTIMENT_COLOR[l]} stroke="var(--surface)" strokeWidth={2}
            radius={i === 2 ? [0, 4, 4, 0] : i === 0 ? [4, 0, 0, 4] : 0} maxBarSize={22} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Emotion radar; accepts 1-2 series (compare mode overlays two). */
export function EmotionRadar({ series, height = 260 }: { series: { name: string; color: string; values: Record<string, number> }[]; height?: number }) {
  const axes = Object.keys(series[0]?.values ?? {}).filter((k) => k !== "neutral");
  const data = axes.map((a) => ({ axis: cap(a), ...Object.fromEntries(series.map((s) => [s.name, s.values[a] ?? 0])) }));
  // Scale to the data (rounded up to 0.25) so weak emotions stay readable; tooltips show the true value.
  const peak = Math.max(0.25, ...data.flatMap((d) => series.map((s) => Number(d[s.name as keyof typeof d]) || 0)));
  const max = Math.min(1, Math.ceil(peak * 4) / 4);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <RadarChart data={data} outerRadius="72%">
        <PolarGrid />
        <PolarAngleAxis dataKey="axis" tick={{ fill: "var(--ink-2)", fontSize: 11 }} />
        <PolarRadiusAxis type="number" domain={[0, max]} allowDataOverflow allowDecimals tick={false} axisLine={false} />
        <Tooltip content={<ChartTooltip format={(v) => `${(v * 100).toFixed(0)}%`} />} />
        {series.map((s) => (
          <Radar key={s.name} name={s.name} dataKey={s.name} stroke={s.color} strokeWidth={2} fill={s.color} fillOpacity={0.18}
            dot={{ r: 3, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }} />
        ))}
      </RadarChart>
    </ResponsiveContainer>
  );
}

/** Diverging bars around zero (sentence-level polarity, net sentiment per group). */
export function DivergingBars({ data, height = 200, domain = [-1, 1], format }:
  { data: { name: string; value: number; tip?: string }[]; height?: number; domain?: [number, number]; format?: (v: number) => string }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 0, right: 8, top: 8, bottom: 0 }} barCategoryGap="20%">
        <CartesianGrid vertical={false} />
        <XAxis dataKey="name" tickLine={false} axisLine={false} interval="preserveStartEnd" />
        <YAxis domain={domain} tickLine={false} axisLine={false} width={36} tickFormatter={(v) => (format ? format(v) : String(v))} />
        <ReferenceLine y={0} stroke="var(--axis)" />
        <Tooltip cursor={tooltipCursor}
          content={<ChartTooltip title={(l, row) => (row?.tip as string) ?? String(l)} format={(v) => (format ? format(v) : v.toFixed(2))} />} />
        <Bar dataKey="value" name="polarity" radius={[4, 4, 4, 4]} maxBarSize={28}>
          {data.map((d, i) => <Cell key={i} fill={d.value >= 0 ? "var(--pos)" : "var(--neg)"} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
