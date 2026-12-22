import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Eraser, Loader2, ScanText, Wand2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { api } from "@/api/client";
import type { AnalyzeOptions } from "@/api/types";
import { PageHeader } from "@/components/Layout";
import { DEFAULT_OPTIONS, OptionsBar } from "@/components/OptionsBar";
import { ReportView } from "@/components/ReportView";
import { Button, Card, Empty, ErrorBox, Kbd } from "@/components/ui";

const MAX = 5000;

export default function AnalyzePage() {
  const location = useLocation();
  const navigate = useNavigate();
  const handoff = location.state as { text?: string; autorun?: boolean } | null;
  const [text, setText] = useState(handoff?.text ?? "");
  const [opts, setOpts] = useState<AnalyzeOptions>(DEFAULT_OPTIONS);
  const qc = useQueryClient();
  const resultsRef = useRef<HTMLDivElement>(null);
  const examples = useQuery({ queryKey: ["examples"], queryFn: api.examples, staleTime: Infinity });
  const run = useMutation({
    mutationFn: (t: string) => api.analyze(t, opts),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["history"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    },
  });
  const submit = (t = text) => t.trim() && run.mutate(t.trim());

  // Text handed over from the Overview page or the command palette.
  const handoffText = handoff?.text;
  useEffect(() => {
    if (!handoffText) return;
    setText(handoffText);
    if (handoff?.autorun) run.mutate(handoffText);
    navigate(location.pathname, { replace: true, state: null }); // consume, so refresh does not re-run
  }, [handoffText]);

  return (
    <>
      <PageHeader eyebrow="Deep analysis" title="Analyze a text"
        subtitle="Sentiment from a 3-model ensemble, plus emotions, sarcasm, toxicity, per-aspect opinions and a word-level explanation of the decision." />

      <Card className="overflow-hidden transition-shadow focus-within:border-accent/40 focus-within:ring-4 focus-within:ring-accent-soft">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(); }}
          rows={5}
          maxLength={MAX}
          aria-label="Text to analyze"
          placeholder="Paste a post, review or comment… e.g. I love the new app design, but the battery drain since the update is unacceptable!"
          className="block w-full resize-y bg-transparent px-5 pt-5 pb-3 text-[16px] leading-relaxed text-ink placeholder:text-ink-3 focus:outline-none"
        />
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line bg-surface-2/50 px-5 py-3">
          <OptionsBar value={opts} onChange={setOpts} />
          <div className="flex items-center gap-3">
            <span className="tabular hidden text-xs text-ink-3 sm:inline">{text.length.toLocaleString()} / {MAX.toLocaleString()}</span>
            {text && <Button variant="ghost" size="sm" onClick={() => setText("")} aria-label="Clear text" title="Clear"><Eraser className="size-4" /></Button>}
            <Button size="lg" onClick={() => submit()} loading={run.isPending} disabled={!text.trim()}>
              {!run.isPending && <Wand2 className="size-4" />} Analyze
              <span className="ml-1 hidden items-center gap-0.5 md:inline-flex">
                <kbd className="rounded bg-white/15 px-1 text-[10px] font-medium">Ctrl</kbd><kbd className="rounded bg-white/15 px-1 text-[10px] font-medium">↵</kbd>
              </span>
            </Button>
          </div>
        </div>
      </Card>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-ink-3">Examples:</span>
        {examples.data?.map((ex) => (
          <button key={ex.title} onClick={() => { setText(ex.text); submit(ex.text); }}
            className="rounded-full border border-line bg-surface px-3 py-1 text-xs text-ink-2 shadow-card transition-colors hover:border-accent/40 hover:text-ink">
            {ex.title}
          </button>
        ))}
      </div>

      <div ref={resultsRef} className="mt-8 scroll-mt-24">
        {run.isError && <ErrorBox error={run.error} />}
        {run.isPending && <Progress opts={opts} />}
        {run.data && !run.isPending && <ReportView report={run.data} />}
        {!run.data && !run.isPending && !run.isError && (
          <Empty icon={<ScanText className="size-6" />} title="Your analysis will appear here">
            Type some text or pick an example. The "Sarcasm" and "Mixed product review" examples show where a single sentiment model gets it wrong.
            <div className="mt-3 inline-flex items-center gap-1 text-xs">Press <Kbd>Ctrl</Kbd> <Kbd>Enter</Kbd> to run.</div>
          </Empty>
        )}
      </div>
    </>
  );
}

/** Honest progress: the server does not stream, so show elapsed time and what is being run. */
function Progress({ opts }: { opts: AnalyzeOptions }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const t0 = performance.now();
    const id = setInterval(() => setElapsed((performance.now() - t0) / 1000), 100);
    return () => clearInterval(id);
  }, []);
  const steps = [
    opts.mode === "ensemble" ? "Sentiment ensemble: Twitter-RoBERTa, BERTweet, XLM-R" : "Sentiment: Twitter-RoBERTa",
    ...(opts.analyzers.includes("emotion") ? ["Emotions: GoEmotions, 28 labels"] : []),
    ...(opts.analyzers.includes("irony") ? ["Sarcasm: TweetEval irony"] : []),
    ...(opts.analyzers.includes("toxicity") ? ["Toxicity: Jigsaw, 6 categories"] : []),
    ...(opts.analyzers.includes("aspects") ? ["Aspects: DeBERTa-v3 ABSA"] : []),
    ...(opts.explain ? ["Explanation: Integrated Gradients"] : []),
  ];
  return (
    <Card className="fade-up p-6">
      <div className="flex items-center gap-3">
        <span className="grid size-10 place-items-center rounded-xl bg-accent-soft text-accent-ink"><Loader2 className="size-5 animate-spin" /></span>
        <div>
          <div className="text-[15px] font-semibold text-ink">Running {steps.length} analyses…</div>
          <div className="tabular text-xs text-ink-3">{elapsed.toFixed(1)} s elapsed</div>
        </div>
      </div>
      <ul className="mt-5 grid gap-2 sm:grid-cols-2">
        {steps.map((s, i) => (
          <li key={s} className="flex items-center gap-2.5 rounded-xl border border-line bg-surface-2/60 px-3 py-2 text-sm">
            <span className="size-1.5 animate-pulse rounded-full bg-accent" style={{ animationDelay: `${i * 150}ms` }} />
            <span className="text-ink-2">{s}</span>
          </li>
        ))}
      </ul>
      {elapsed > 6 && (
        <p className="fade-in mt-4 text-xs text-ink-3">The first request loads the models into memory (about 30-60 s on CPU). After that, analyses take about a second. "Warm up now" in the sidebar does this ahead of time.</p>
      )}
    </Card>
  );
}
