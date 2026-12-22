import { useMutation } from "@tanstack/react-query";
import { ArrowLeftRight, Columns2 } from "lucide-react";
import { useState } from "react";
import { api } from "@/api/client";
import type { Report } from "@/api/types";
import { EmotionRadar } from "@/components/charts";
import { PageHeader } from "@/components/Layout";
import { DEFAULT_OPTIONS } from "@/components/OptionsBar";
import { Button, Card, CardHeader, Empty, ErrorBox, LabelPill, Legend, ProbBar, Skeleton } from "@/components/ui";
import { cap, pct, signed } from "@/lib/format";

const A_COLOR = "var(--s1)";
const B_COLOR = "var(--s2)";

export default function ComparePage() {
  const [a, setA] = useState("The battery lasts two full days and the camera is incredible. Best phone I've owned.");
  const [b, setB] = useState("Camera is decent but the battery barely survives the afternoon and it overheats while charging.");
  // Requests run one after the other: the API serialises inference, so parallel calls give no speed-up.
  const run = useMutation({
    mutationFn: async () => {
      const opts = { ...DEFAULT_OPTIONS, explain: false };
      const ra = await api.analyze(a, opts, false);
      const rb = await api.analyze(b, opts, false);
      return [ra, rb] as const;
    },
  });

  return (
    <>
      <PageHeader title="Compare two texts" subtitle="Side-by-side sentiment, emotion and aspect breakdown: competitor reviews, A/B copy, before/after a release." />
      <div className="grid gap-4 md:grid-cols-[1fr_auto_1fr]">
        <TextBox label="Text A" color={A_COLOR} value={a} onChange={setA} />
        <button className="self-center rounded-full border border-line p-2 text-ink-3 hover:text-ink" title="Swap" onClick={() => { setA(b); setB(a); }}>
          <ArrowLeftRight className="size-4" />
        </button>
        <TextBox label="Text B" color={B_COLOR} value={b} onChange={setB} />
      </div>
      <div className="mt-3 flex justify-end">
        <Button onClick={() => run.mutate()} loading={run.isPending} disabled={!a.trim() || !b.trim()}><Columns2 className="size-4" />Compare</Button>
      </div>
      <div className="mt-6">
        {run.isError && <ErrorBox error={run.error} />}
        {run.isPending && <Skeleton className="h-96" />}
        {run.data && !run.isPending && <Comparison a={run.data[0]} b={run.data[1]} />}
        {!run.data && !run.isPending && <Empty icon={<Columns2 className="size-8" />} title="Enter two texts and press Compare" />}
      </div>
    </>
  );
}

function TextBox({ label, color, value, onChange }: { label: string; color: string; value: string; onChange: (v: string) => void }) {
  return (
    <Card className="p-4">
      <div className="mb-2 flex items-center gap-2 text-xs font-medium text-ink-2"><span className="size-2.5 rounded-sm" style={{ background: color }} />{label}</div>
      <textarea value={value} onChange={(e) => onChange(e.target.value)} rows={5} maxLength={5000}
        className="w-full resize-y rounded-lg border border-line bg-surface-2 p-3 text-sm text-ink focus:border-accent focus:outline-none" />
    </Card>
  );
}

function Comparison({ a, b }: { a: Report; b: Report }) {
  const terms = Array.from(new Set([...(a.aspects ?? []), ...(b.aspects ?? [])].map((x) => x.term)));
  const delta = b.sentiment.score - a.sentiment.score;
  return (
    <div className="grid gap-4 fade-up lg:grid-cols-2">
      {[a, b].map((r, i) => (
        <Card key={i}>
          <CardHeader title={i === 0 ? "Text A" : "Text B"} subtitle={r.sentiment.method} />
          <div className="space-y-3 px-5 pb-5">
            <div className="flex items-center gap-3"><LabelPill label={r.sentiment.label} size="lg" value={r.sentiment.confidence} />
              <span className="text-sm text-ink-2">polarity <span className="tabular text-ink">{signed(r.sentiment.score, 2)}</span></span>
              {r.irony?.is_ironic && <span className="text-xs text-ink-3">· ironic ({pct(r.irony.probability)})</span>}
            </div>
            <ProbBar probs={r.sentiment.probabilities} showLabels />
            <div className="text-xs text-ink-3">Dominant emotion: <span className="text-ink">{cap(r.emotion?.dominant ?? "–")}</span></div>
          </div>
        </Card>
      ))}
      <Card>
        <CardHeader title="Emotion overlay" subtitle={`B is ${signed(delta, 2)} polarity vs A`} action={<Legend items={[{ label: "Text A", color: A_COLOR }, { label: "Text B", color: B_COLOR }]} />} />
        <EmotionRadar height={280} series={[
          { name: "Text A", color: A_COLOR, values: a.emotion?.ekman ?? {} },
          { name: "Text B", color: B_COLOR, values: b.emotion?.ekman ?? {} },
        ]} />
      </Card>
      <Card>
        <CardHeader title="Aspect by aspect" subtitle="Same feature, different opinion?" />
        <div className="px-5 pb-5">
          {terms.length === 0 ? <p className="text-sm text-ink-3">No aspects detected in either text.</p> : (
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-ink-3"><th className="pb-2 font-medium">Aspect</th><th className="pb-2 font-medium">Text A</th><th className="pb-2 font-medium">Text B</th></tr></thead>
              <tbody>
                {terms.map((t) => {
                  const fa = a.aspects?.find((x) => x.term === t);
                  const fb = b.aspects?.find((x) => x.term === t);
                  return (
                    <tr key={t} className="border-t border-line">
                      <td className="py-2 text-ink">{t}</td>
                      <td className="py-2">{fa ? <LabelPill label={fa.label} value={fa.confidence} /> : <span className="text-xs text-ink-3">not mentioned</span>}</td>
                      <td className="py-2">{fb ? <LabelPill label={fb.label} value={fb.confidence} /> : <span className="text-xs text-ink-3">not mentioned</span>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </Card>
    </div>
  );
}
