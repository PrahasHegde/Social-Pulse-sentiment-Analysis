import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { History as HistoryIcon, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/api/client";
import type { Label } from "@/api/types";
import { ChartTooltip, tooltipCursor } from "@/components/charts";
import { PageHeader } from "@/components/Layout";
import { Button, Card, CardHeader, Empty, ErrorBox, LabelPill, Legend, Segmented, Stat } from "@/components/ui";
import { LABELS, SENTIMENT_COLOR, cap, nss, relativeTime, signed } from "@/lib/format";

const PAGE = 20;

export default function HistoryPage() {
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [label, setLabel] = useState<Label | "">("");
  const [offset, setOffset] = useState(0);
  const stats = useQuery({ queryKey: ["history", "stats"], queryFn: api.historyStats });
  const list = useQuery({ queryKey: ["history", q, label, offset], queryFn: () => api.history({ q, label, limit: PAGE, offset }) });
  const del = useMutation({ mutationFn: api.deleteHistory, onSuccess: () => qc.invalidateQueries({ queryKey: ["history"] }) });

  const s = stats.data;
  return (
    <>
      <PageHeader title="History" subtitle="Every deep analysis is stored in SQLite, so you can search, revisit and track sentiment over time." />
      {s && s.total > 0 && (
        <div className="mb-4 grid gap-4 lg:grid-cols-4">
          <div className="grid grid-cols-2 gap-3 lg:col-span-1 lg:grid-cols-1">
            <Stat label="Analyses" value={s.total} />
            <Stat label="Net sentiment" value={signed(nss(s.counts), 1)} tone={nss(s.counts) >= 0 ? "good" : "bad"} hint="% pos − % neg" />
            <Stat label="Top emotion" value={cap(s.emotions[0]?.label ?? "–")} />
          </div>
          <Card className="lg:col-span-3">
            <CardHeader title="Analyses per day" action={<Legend items={LABELS.map((l) => ({ label: cap(l), color: SENTIMENT_COLOR[l] }))} />} />
            <div className="px-3 pb-3">
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={s.daily} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="date" tickLine={false} axisLine={false} minTickGap={16} />
                  <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={30} />
                  <Tooltip cursor={tooltipCursor} content={<ChartTooltip />} />
                  {LABELS.map((l, i) => <Bar key={l} dataKey={l} name={l} stackId="d" fill={SENTIMENT_COLOR[l]} stroke="var(--surface)" strokeWidth={2} radius={i === 2 ? [4, 4, 0, 0] : 0} maxBarSize={40} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}

      <Card>
        <CardHeader title="Saved analyses" subtitle={list.data ? `${list.data.total} total` : ""} action={
          <div className="flex items-center gap-2">
            <input value={q} onChange={(e) => { setQ(e.target.value); setOffset(0); }} placeholder="Search text…"
              className="w-48 rounded-lg border border-line bg-surface-2 px-2.5 py-1 text-xs text-ink focus:border-accent focus:outline-none" />
            <Segmented<Label | ""> value={label} onChange={(v) => { setLabel(v); setOffset(0); }}
              options={[{ value: "", label: "All" }, { value: "positive", label: "Pos" }, { value: "neutral", label: "Neu" }, { value: "negative", label: "Neg" }]} />
          </div>
        } />
        {list.isError && <div className="px-5 pb-5"><ErrorBox error={list.error} /></div>}
        {list.data?.items.length === 0 ? (
          <div className="px-5 pb-5"><Empty icon={<HistoryIcon className="size-8" />} title="Nothing here yet">Run an analysis on the Analyze page and it will appear here.</Empty></div>
        ) : (
          <ul className="divide-y divide-line border-t border-line">
            {list.data?.items.map((it) => (
              <li key={it.id} className="group flex items-center gap-4 px-5 py-3 hover:bg-surface-2">
                <Link to={`/history/${it.id}`} className="min-w-0 flex-1">
                  <p className="truncate text-sm text-ink">{it.text}</p>
                  <p className="mt-0.5 text-xs text-ink-3">{relativeTime(it.created_at)}{it.dominant_emotion && ` · ${cap(it.dominant_emotion)}`}</p>
                </Link>
                <LabelPill label={it.label} value={it.confidence} />
                <button aria-label="Delete" onClick={() => del.mutate(it.id)} className="text-ink-3 opacity-0 hover:text-critical group-hover:opacity-100"><Trash2 className="size-4" /></button>
              </li>
            ))}
          </ul>
        )}
        {list.data && list.data.total > PAGE && (
          <div className="flex justify-end gap-2 px-5 py-3">
            <Button variant="ghost" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>Prev</Button>
            <Button variant="ghost" disabled={offset + PAGE >= list.data.total} onClick={() => setOffset(offset + PAGE)}>Next</Button>
          </div>
        )}
      </Card>
    </>
  );
}
