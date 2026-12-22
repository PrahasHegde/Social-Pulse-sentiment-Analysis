import { useMutation, useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ExternalLink, Radio, Search } from "lucide-react";
import { useState } from "react";
import { api } from "@/api/client";
import type { Label, Mode, SourceItem } from "@/api/types";
import { Insights } from "@/components/Insights";
import { PageHeader } from "@/components/Layout";
import { AspectChips, Badge, Button, Card, CardHeader, Empty, ErrorBox, LabelPill, Segmented, Skeleton } from "@/components/ui";
import { cap, relativeTime } from "@/lib/format";

export default function LivePage() {
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources });
  const [source, setSource] = useState("bluesky");
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(40);
  const [mode, setMode] = useState<Mode>("fast");
  const run = useMutation({ mutationFn: () => api.fetchSource(source, query || current?.placeholder || "", limit, mode) });
  const current = sources.data?.find((s) => s.id === source);

  return (
    <>
      <PageHeader title="Live social feeds" subtitle="Pull the latest public posts for any keyword and analyse them in one batched pass. Real data only: if a source is unavailable you get an error, never mock posts." />
      <Card className="p-4">
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <div className="mb-1 text-xs text-ink-3">Source</div>
            <div className="flex gap-1.5">
              {sources.data?.map((s) => (
                <button key={s.id} onClick={() => setSource(s.id)} disabled={!s.available}
                  title={s.available ? "" : "Needs SP_REDDIT_CLIENT_ID / SP_REDDIT_CLIENT_SECRET in backend/.env"}
                  className={clsx("rounded-lg border px-3 py-2 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-40",
                    source === s.id ? "border-accent bg-accent-soft text-ink" : "border-line text-ink-2 hover:text-ink")}>
                  {s.name}
                </button>
              ))}
            </div>
          </div>
          <label className="min-w-[220px] flex-1">
            <span className="mb-1 block text-xs text-ink-3">{current?.query_label ?? "Query"}</span>
            <div className="relative">
              <Search className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-ink-3" />
              <input value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === "Enter" && run.mutate()}
                placeholder={current?.placeholder}
                className="w-full rounded-lg border border-line bg-surface-2 py-2 pl-9 pr-3 text-sm text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none" />
            </div>
          </label>
          <label>
            <span className="mb-1 block text-xs text-ink-3">Posts</span>
            <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}
              className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-sm text-ink">
              {[20, 40, 60, 100].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
          <Segmented<Mode> value={mode} onChange={setMode} options={[{ value: "fast", label: "Fast" }, { value: "ensemble", label: "Ensemble" }]} />
          <Button onClick={() => run.mutate()} loading={run.isPending}><Radio className="size-4" />Fetch & analyse</Button>
        </div>
      </Card>

      <div className="mt-6 space-y-4">
        {run.isError && <ErrorBox error={run.error} />}
        {run.isPending && <Skeleton className="h-96" />}
        {run.data && !run.isPending && (run.data.items.length === 0
          ? <Empty icon={<Search className="size-8" />} title="No posts found">Try a broader query.</Empty>
          : (
            <div className="grid gap-4 xl:grid-cols-3">
              <div className="xl:col-span-2"><Insights summary={run.data.summary} /></div>
              <Feed items={run.data.items} />
            </div>
          ))}
        {!run.data && !run.isPending && !run.isError && (
          <Empty icon={<Radio className="size-8" />} title="Pick a source and a keyword">Bluesky and Hacker News work out of the box. Reddit needs OAuth credentials.</Empty>
        )}
      </div>
    </>
  );
}

function Feed({ items }: { items: SourceItem[] }) {
  const [filter, setFilter] = useState<Label | "all">("all");
  const shown = items.filter((i) => filter === "all" || i.label === filter);
  return (
    <Card className="self-start xl:sticky xl:top-6">
      <CardHeader title="Feed" subtitle={`${items.length} posts`} action={
        <Segmented<Label | "all"> value={filter} onChange={setFilter}
          options={[{ value: "all", label: "All" }, { value: "positive", label: "Pos" }, { value: "neutral", label: "Neu" }, { value: "negative", label: "Neg" }]} />
      } />
      <ul className="max-h-[1400px] space-y-2 overflow-y-auto px-3 pb-3">
        {shown.map((i) => (
          <li key={i.id} className="rounded-lg border border-line p-3">
            <div className="mb-1.5 flex items-center justify-between gap-2 text-xs text-ink-3">
              <span className="truncate">@{i.author} · {relativeTime(i.created_at)}</span>
              <a href={i.url} target="_blank" rel="noreferrer noopener" className="hover:text-ink" aria-label="Open original"><ExternalLink className="size-3.5" /></a>
            </div>
            <p className="line-clamp-5 whitespace-pre-line text-sm leading-relaxed text-ink">{i.text}</p>
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <LabelPill label={i.label} value={i.confidence} />
              {i.emotion !== "neutral" && <Badge>{cap(i.emotion)}</Badge>}
              {i.is_ironic && <Badge tone="warning">ironic</Badge>}
              {i.is_toxic && <Badge tone="critical">toxic</Badge>}
            </div>
            {i.aspects.length > 0 && <div className="mt-2"><AspectChips aspects={i.aspects} /></div>}
          </li>
        ))}
      </ul>
    </Card>
  );
}
