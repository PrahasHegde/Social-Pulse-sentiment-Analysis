import type { AnalyzeOptions, AnalyzerName, Mode } from "@/api/types";
import { ChipToggle, Segmented } from "@/components/ui";

const ANALYZERS: { id: AnalyzerName; label: string }[] = [
  { id: "aspects", label: "Aspects" },
  { id: "emotion", label: "Emotions" },
  { id: "irony", label: "Irony" },
  { id: "toxicity", label: "Toxicity" },
];

export const DEFAULT_OPTIONS: AnalyzeOptions = {
  mode: "ensemble",
  analyzers: ["aspects", "emotion", "irony", "toxicity"],
  explain: true,
  custom_aspects: [],
};

export function OptionsBar({ value, onChange, showExplain = true }: { value: AnalyzeOptions; onChange: (o: AnalyzeOptions) => void; showExplain?: boolean }) {
  const toggle = (a: AnalyzerName) =>
    onChange({ ...value, analyzers: value.analyzers.includes(a) ? value.analyzers.filter((x) => x !== a) : [...value.analyzers, a] });
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
      <Segmented<Mode> value={value.mode} onChange={(mode) => onChange({ ...value, mode })} options={[
        { value: "ensemble", label: "Ensemble (3 models)", hint: "Mean of Twitter-RoBERTa, BERTweet and XLM-R: +0.85 macro-F1 on TweetEval (p ≤ 0.001)" },
        { value: "fast", label: "Fast (single model)", hint: "Twitter-RoBERTa only" },
      ]} />
      <div className="flex flex-wrap items-center gap-1.5">
        {ANALYZERS.map((a) => <ChipToggle key={a.id} active={value.analyzers.includes(a.id)} onClick={() => toggle(a.id)}>{a.label}</ChipToggle>)}
        {showExplain && <ChipToggle active={value.explain} onClick={() => onChange({ ...value, explain: !value.explain })}>Explain (XAI)</ChipToggle>}
      </div>
      {value.analyzers.includes("aspects") && (
        <input
          className="w-56 rounded-lg border border-line bg-surface-2 px-2.5 py-1 text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none"
          placeholder="Custom aspects: camera, delivery"
          defaultValue={value.custom_aspects.join(", ")}
          onBlur={(e) => onChange({ ...value, custom_aspects: e.target.value.split(",").map((s) => s.trim()).filter(Boolean) })}
        />
      )}
    </div>
  );
}
