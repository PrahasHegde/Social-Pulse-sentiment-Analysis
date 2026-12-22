import clsx from "clsx";
import { Brain, Gauge, Layers, MessageSquareQuote, ShieldAlert, Sparkles, Tags, Timer } from "lucide-react";
import type { Report } from "@/api/types";
import { DivergingBars, EmotionRadar } from "@/components/charts";
import { Badge, Card, CardHeader, LabelPill, Meter, ProbBar } from "@/components/ui";
import { SENTIMENT_COLOR, cap, pct, segments, signed } from "@/lib/format";

export function ReportView({ report }: { report: Report }) {
  return (
    <div className="stagger grid gap-4 lg:grid-cols-12">
      <Verdict report={report} className="lg:col-span-5" />
      <ExplanationCard report={report} className="lg:col-span-7" />
      {report.aspects && <AspectsCard report={report} className="lg:col-span-7" />}
      {report.emotion && <EmotionCard report={report} className="lg:col-span-5" />}
      {report.sentences && report.sentences.length > 1 && <SentenceArc report={report} className="lg:col-span-7" />}
      <SafetyCard report={report} className={report.sentences && report.sentences.length > 1 ? "lg:col-span-5" : "lg:col-span-6"} />
      <TextCard report={report} className={report.sentences && report.sentences.length > 1 ? "lg:col-span-12" : "lg:col-span-6"} />
    </div>
  );
}

function ConfidenceRing({ value, color, size = 112 }: { value: number; color: string; size?: number }) {
  const stroke = 9, r = (size - stroke) / 2, c = 2 * Math.PI * r;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="shrink-0 -rotate-90" role="img" aria-label={`confidence ${pct(value)}`}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--surface-3)" strokeWidth={stroke} />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={stroke} strokeLinecap="round"
        strokeDasharray={c} strokeDashoffset={c * (1 - value)} style={{ transition: "stroke-dashoffset 0.9s cubic-bezier(0.2,0.7,0.2,1)" }} />
      <text x={size / 2} y={size / 2 - 5} textAnchor="middle" dominantBaseline="middle" className="tabular" transform={`rotate(90 ${size / 2} ${size / 2})`}
        style={{ fill: "var(--ink)", fontSize: 22, fontWeight: 600 }}>{pct(value)}</text>
      <text x={size / 2} y={size / 2 + 15} textAnchor="middle" dominantBaseline="middle" transform={`rotate(90 ${size / 2} ${size / 2})`} style={{ fill: "var(--ink-3)", fontSize: 10 }}>confidence</text>
    </svg>
  );
}

function Verdict({ report, className }: { report: Report; className?: string }) {
  const s = report.sentiment;
  const models = Object.entries(s.models);
  const color = SENTIMENT_COLOR[s.label];
  return (
    <Card className={clsx("overflow-hidden", className)}>
      <div className="relative px-5 pt-5 pb-5" style={{ background: `linear-gradient(180deg, color-mix(in oklab, ${color} 9%, transparent), transparent)` }}>
        <div className="mb-3 flex items-center gap-2 text-[13px] text-ink-3"><Gauge className="size-4" /> Overall sentiment · {s.method}</div>
        <div className="flex items-center gap-5">
          <ConfidenceRing value={s.confidence} color={color} />
          <div className="min-w-0">
            <div className="text-[40px] font-semibold leading-none tracking-[-0.03em]" style={{ color }}>{cap(s.label)}</div>
            <div className="mt-2 text-sm text-ink-2">polarity <span className="tabular font-medium text-ink">{signed(s.score, 2)}</span> on a −1 to +1 scale</div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {report.is_mixed && <Badge tone="accent" icon={<Layers className="size-3" />}>Mixed: aspects disagree</Badge>}
              {report.irony?.is_ironic && <Badge tone="warning" icon={<Sparkles className="size-3" />}>Sarcasm flagged</Badge>}
              {report.toxicity?.is_toxic && <Badge tone="critical" icon={<ShieldAlert className="size-3" />}>Toxic language</Badge>}
            </div>
          </div>
        </div>
      </div>
      <div className="px-5 pb-5">
        <PolarityScale score={s.score} />
        <div className="mt-5">
          <div className="mb-2 text-xs font-medium text-ink-3">Class probabilities</div>
          <ProbBar probs={s.probabilities} height={12} showLabels />
        </div>

        {models.length > 1 && (
          <div className="mt-5 rounded-xl border border-line bg-surface-2/60 p-3.5">
            <div className="mb-2.5 text-xs font-medium text-ink-3">Base models vs. ensemble</div>
            <div className="space-y-2.5">
              {[...models, ["ensemble", s.probabilities] as const].map(([name, probs]) => (
                <div key={name} className="grid grid-cols-[110px_1fr] items-center gap-3 text-xs">
                  <span className={clsx("truncate", name === "ensemble" ? "font-semibold text-ink" : "text-ink-2")}>{name}</span>
                  <ProbBar probs={probs} height={name === "ensemble" ? 10 : 7} />
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

function PolarityScale({ score }: { score: number }) {
  const left = ((score + 1) / 2) * 100;
  return (
    <div className="mt-5">
      <div className="relative h-2 rounded-full" style={{ background: "linear-gradient(90deg, var(--neg), var(--neu) 50%, var(--pos))" }}>
        <div className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface bg-ink shadow"
          style={{ left: `${left}%` }} title={`polarity ${score.toFixed(2)}`} />
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-ink-3"><span>−1 negative</span><span>0</span><span>positive +1</span></div>
    </div>
  );
}

function ExplanationCard({ report, className }: { report: Report; className?: string }) {
  const ex = report.explanation;
  const color = SENTIMENT_COLOR[report.sentiment.label];
  return (
    <Card className={className}>
      <CardHeader title="Why the model decided this" icon={<Brain className="size-4" />}
        subtitle={ex ? <>Integrated Gradients toward <b className="text-ink-2">{ex.target}</b> ({ex.steps} steps, completeness error {Math.abs(ex.convergence_delta).toFixed(3)})</>
          : "Explanation disabled for this run"} />
      <div className="px-5 pb-5">
        {ex ? (
          <>
            <p className="rounded-xl border border-line bg-surface-2/60 p-4 text-[15px] leading-9">
              {segments(ex.text, ex.tokens.map((t, i) => ({ start: t.start, end: t.end, key: String(i) }))).map((seg, i) => {
                if (seg.key === undefined) return <span key={i}>{seg.text}</span>;
                const tok = ex.tokens[Number(seg.key)];
                const strength = Math.abs(tok.score);
                return tok.score >= 0 ? (
                  <mark key={i} title={`supports ${ex.target}: ${tok.score.toFixed(2)}`} className="rounded px-0.5 py-1 text-ink"
                    style={{ background: `color-mix(in oklab, ${color} ${Math.round(strength * 70)}%, transparent)` }}>{seg.text}</mark>
                ) : (
                  <mark key={i} title={`against ${ex.target}: ${tok.score.toFixed(2)}`} className="rounded bg-transparent px-0.5 text-ink"
                    style={{ textDecoration: strength > 0.15 ? "underline dashed" : undefined, textDecorationColor: "var(--ink-3)", textUnderlineOffset: 5,
                      textDecorationThickness: Math.max(1, strength * 3) }}>{seg.text}</mark>
                );
              })}
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-ink-3">
              <span className="inline-flex items-center gap-1.5"><span className="h-3 w-6 rounded" style={{ background: `color-mix(in oklab, ${color} 60%, transparent)` }} />pushes toward <b className="text-ink-2">{ex.target}</b></span>
              <span className="inline-flex items-center gap-1.5"><span className="w-6 border-b-2 border-dashed border-ink-3" />pushes away</span>
              <span>P({ex.target}) went from {pct(ex.prob_baseline)} on an empty input to {pct(ex.prob_input)} on the real text</span>
            </div>
            <TopTokens tokens={ex.tokens} />
          </>
        ) : <p className="text-sm text-ink-3">Enable "Explain" to compute token attributions.</p>}
      </div>
    </Card>
  );
}

function TopTokens({ tokens }: { tokens: { text: string; score: number }[] }) {
  const ranked = [...tokens].filter((t) => /\w/.test(t.text)).sort((a, b) => Math.abs(b.score) - Math.abs(a.score)).slice(0, 6);
  return (
    <div className="mt-4 grid gap-x-6 gap-y-2 sm:grid-cols-2">
      {ranked.map((t, i) => (
        <div key={i} className="grid grid-cols-[90px_1fr_44px] items-center gap-2 text-xs">
          <span className="truncate font-mono text-ink">{t.text}</span>
          <div className="relative h-1.5 rounded-full bg-surface-3">
            <div className="absolute top-0 h-full rounded-full" style={{
              width: `${Math.abs(t.score) * 50}%`, left: t.score >= 0 ? "50%" : `${50 - Math.abs(t.score) * 50}%`,
              background: t.score >= 0 ? "var(--ink-2)" : "var(--ink-3)", opacity: t.score >= 0 ? 1 : 0.6,
            }} />
            <div className="absolute left-1/2 top-[-3px] h-3 w-px bg-axis" style={{ background: "var(--axis)" }} />
          </div>
          <span className="tabular text-right text-ink-2">{signed(t.score, 2)}</span>
        </div>
      ))}
    </div>
  );
}

function AspectsCard({ report, className }: { report: Report; className?: string }) {
  const aspects = report.aspects ?? [];
  return (
    <Card className={className}>
      <CardHeader title="Aspect-based sentiment" icon={<Tags className="size-4" />}
        subtitle="How the text feels about each thing it mentions (DeBERTa-v3 ABSA)" />
      <div className="px-5 pb-5">
        {aspects.length === 0 ? (
          <p className="text-sm text-ink-3">No known aspects found. Add your own terms in the options (e.g. "camera, delivery").</p>
        ) : (
          <>
            <div className="mb-4 flex flex-wrap gap-2">
              {report.aspect_categories?.map((c) => (
                <div key={c.category} className="flex items-center gap-2 rounded-xl border border-line bg-surface-2/60 px-2.5 py-1.5 text-xs">
                  <span className="text-ink-2">{c.category}</span>
                  <LabelPill label={c.label} />
                </div>
              ))}
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2">
              {aspects.map((a, i) => (
                <div key={i} className="rounded-xl border border-line bg-surface-2/40 p-3.5 transition-colors hover:border-line-strong">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-ink">{a.term}</div>
                      <div className="text-[11px] text-ink-3">{a.category}</div>
                    </div>
                    <LabelPill label={a.label} value={a.confidence} />
                  </div>
                  <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-ink-2">
                    <MessageSquareQuote className="mr-1 inline size-3 text-ink-3" />
                    {highlight(a.evidence, a.term)}
                  </p>
                  <div className="mt-2"><ProbBar probs={a.probabilities} height={5} /></div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </Card>
  );
}

function highlight(sentence: string, term: string) {
  const i = sentence.toLowerCase().indexOf(term.toLowerCase());
  if (i < 0) return sentence;
  return <>{sentence.slice(0, i)}<b className="font-semibold text-ink">{sentence.slice(i, i + term.length)}</b>{sentence.slice(i + term.length)}</>;
}

function EmotionCard({ report, className }: { report: Report; className?: string }) {
  const e = report.emotion!;
  const top = Object.entries(e.scores).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1]).slice(0, 6);
  return (
    <Card className={className}>
      <CardHeader title="Emotion profile" icon={<Sparkles className="size-4" />}
        subtitle={<>Dominant: <b className="text-ink-2">{cap(e.dominant)}</b>. 28 GoEmotions labels, rolled up to Ekman's 6</>} />
      <div className="px-3"><EmotionRadar series={[{ name: "intensity", color: "var(--s7)", values: e.ekman }]} height={230} /></div>
      <div className="space-y-2.5 px-5 pb-5">
        <div className="text-xs font-medium text-ink-3">Fine-grained (independent sigmoid scores)</div>
        {top.map(([k, v]) => <Meter key={k} label={cap(k)} value={v} color="var(--s7)" />)}
      </div>
    </Card>
  );
}

function SentenceArc({ report, className }: { report: Report; className?: string }) {
  const data = report.sentences!.map((s, i) => ({ name: `S${i + 1}`, value: s.score, tip: s.text.length > 90 ? s.text.slice(0, 90) + "…" : s.text }));
  return (
    <Card className={className}>
      <CardHeader title="Sentiment arc" icon={<Layers className="size-4" />} subtitle="Polarity of each sentence (P(pos) − P(neg)). Hover to read it" />
      <div className="px-3 pb-3"><DivergingBars data={data} height={210} format={(v) => v.toFixed(1)} /></div>
    </Card>
  );
}

function SafetyCard({ report, className }: { report: Report; className?: string }) {
  const tox = report.toxicity;
  return (
    <Card className={className}>
      <CardHeader title="Irony & toxicity" icon={<ShieldAlert className="size-4" />} subtitle="Signals that often fool plain sentiment models" />
      <div className="space-y-4 px-5 pb-5">
        {report.irony && (
          <div>
            <Meter label="Irony score (tweet-trained model)" value={report.irony.probability} color={report.irony.is_ironic ? "var(--warning)" : "var(--ink-3)"} />
            <p className="mt-1.5 text-xs text-ink-3">{report.irony.is_ironic
              ? "Sarcasm flagged: high irony score and the sentiment models disagree. The literal words probably say the opposite of what is meant, so read the sentiment with care."
              : report.irony.probability >= 0.8
                ? "High irony score but the sentiment models agree, so it is not flagged. The irony model over-fires on sincere enthusiasm."
                : "No irony signal."}</p>
          </div>
        )}
        {tox && (
          <div className="space-y-2">
            <div className="text-xs font-medium text-ink-3">Toxicity (Jigsaw categories)</div>
            {Object.entries(tox.scores).map(([k, v]) => (
              <Meter key={k} label={cap(k)} value={v} color={v >= 0.5 ? "var(--critical)" : "var(--ink-3)"} />
            ))}
          </div>
        )}
      </div>
    </Card>
  );
}

function TextCard({ report, className }: { report: Report; className?: string }) {
  const st = report.stats ?? {};
  const stats: [string, string][] = [
    ["Words", String(st.words ?? "–")], ["Sentences", String(st.sentences ?? "–")],
    ["Reading ease", String(st.reading_ease ?? "–")], ["Emojis", String(st.emojis ?? 0)],
    ["Hashtags", String(st.hashtags ?? 0)], ["Mentions", String(st.mentions ?? 0)],
    ["Exclamations", String(st.exclamations ?? 0)], ["UPPERCASE", pct(st.uppercase_ratio ?? 0)],
  ];
  const timings = Object.entries(report.timings_ms).filter(([k]) => k !== "total");
  return (
    <Card className={className}>
      <CardHeader title="Keywords, text stats & latency" icon={<Timer className="size-4" />} subtitle={`Processed in ${Math.round(report.timings_ms.total ?? 0)} ms`} />
      <div className="grid gap-5 px-5 pb-5 md:grid-cols-3">
        <div>
          <div className="mb-2 text-xs font-medium text-ink-3">Key phrases (RAKE)</div>
          <div className="flex flex-wrap gap-1.5">
            {(report.keywords ?? []).map((k) => <Badge key={k.phrase}>{k.phrase}</Badge>)}
          </div>
        </div>
        <div className="grid grid-cols-4 gap-2 md:col-span-1">
          {stats.map(([k, v]) => (
            <div key={k} className="rounded-xl bg-surface-2 px-2.5 py-2">
              <div className="text-[10px] text-ink-3">{k}</div>
              <div className="tabular text-sm text-ink">{v}</div>
            </div>
          ))}
        </div>
        <div className="space-y-1">
          <div className="mb-2 text-xs font-medium text-ink-3">Pipeline stages</div>
          {timings.map(([k, v]) => (
            <div key={k} className="flex justify-between text-xs"><span className="text-ink-2">{k}</span><span className="tabular text-ink">{v.toFixed(0)} ms</span></div>
          ))}
        </div>
      </div>
    </Card>
  );
}
