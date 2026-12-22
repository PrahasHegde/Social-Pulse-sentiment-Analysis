import clsx from "clsx";
import { AlertTriangle, Check, Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import type { Label, Probs } from "@/api/types";
import { LABELS, SENTIMENT_COLOR, cap, pct } from "@/lib/format";

/** Shared look for text inputs and textareas. */
export const inputCls =
  "w-full rounded-xl border border-line bg-surface-2 px-3 py-2 text-sm text-ink placeholder:text-ink-3 " +
  "transition-[border-color,box-shadow] focus:border-accent/60 focus:outline-none focus:ring-4 focus:ring-accent-soft";

export function Card({ className, children, ...rest }: { className?: string; children: ReactNode } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={clsx("rounded-2xl border border-line bg-surface shadow-card", className)} {...rest}>
      {children}
    </div>
  );
}

/** Small tinted square that holds an icon. */
export function IconTile({ children, tone = "default", className }: { children: ReactNode; tone?: "default" | "accent"; className?: string }) {
  return (
    <span className={clsx("inline-grid size-7 shrink-0 place-items-center rounded-lg border",
      tone === "accent" ? "border-accent/20 bg-accent-soft text-accent-ink" : "border-line bg-surface-2 text-ink-2", className)}>
      {children}
    </span>
  );
}

export function CardHeader({ title, subtitle, icon, action }: { title: string; subtitle?: ReactNode; icon?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-3 px-5 pt-5 pb-3">
      <div className="flex min-w-0 items-start gap-3">
        {icon && <IconTile>{icon}</IconTile>}
        <div className="min-w-0">
          <h3 className="text-[15px] font-semibold leading-7 tracking-[-0.01em] text-ink">{title}</h3>
          {subtitle && <p className="text-[13px] leading-snug text-ink-3">{subtitle}</p>}
        </div>
      </div>
      {action}
    </div>
  );
}

export function Stat({ label, value, hint, tone, icon }: { label: string; value: ReactNode; hint?: ReactNode; tone?: "good" | "bad"; icon?: ReactNode }) {
  return (
    <Card className="px-5 py-4">
      <div className="flex items-center justify-between gap-2">
        <div className="text-[13px] font-medium text-ink-3">{label}</div>
        {icon && <span className="text-ink-3">{icon}</span>}
      </div>
      <div className="tabular mt-1.5 text-[28px] font-semibold leading-tight tracking-[-0.02em] text-ink">{value}</div>
      {hint && <div className={clsx("mt-1 text-xs", tone === "good" ? "text-good-ink" : tone === "bad" ? "text-neg" : "text-ink-3")}>{hint}</div>}
    </Card>
  );
}

/** Sentiment pill: colour swatch + text label, so meaning never rests on colour alone. */
export function LabelPill({ label, size = "sm", value }: { label: Label; size?: "sm" | "lg"; value?: number }) {
  const soft = { negative: "bg-neg-soft", neutral: "bg-neu-soft", positive: "bg-pos-soft" }[label];
  return (
    <span className={clsx("inline-flex shrink-0 items-center gap-1.5 rounded-full font-medium text-ink", soft,
      size === "lg" ? "px-3 py-1 text-sm" : "px-2.5 py-0.5 text-xs")}>
      <span className="size-2 rounded-full" style={{ background: SENTIMENT_COLOR[label] }} />
      {cap(label)}
      {value !== undefined && <span className="tabular text-ink-2">{pct(value)}</span>}
    </span>
  );
}

export function Badge({ children, tone = "default", icon }: { children: ReactNode; tone?: "default" | "warning" | "critical" | "accent"; icon?: ReactNode }) {
  return (
    <span className={clsx("inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 text-xs font-medium",
      tone === "default" && "border-line bg-surface-2 text-ink-2",
      tone === "accent" && "border-accent/25 bg-accent-soft text-ink",
      tone === "warning" && "border-warning/40 bg-warning/10 text-ink",
      tone === "critical" && "border-critical/40 bg-critical/10 text-ink")}>
      {icon}
      {children}
    </span>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="inline-flex h-5 min-w-5 items-center justify-center rounded-md border border-line-strong bg-surface-2 px-1.5 font-sans text-[11px] font-medium text-ink-3">
      {children}
    </kbd>
  );
}

export function Button({ variant = "primary", size = "md", loading, className, children, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "ghost"; size?: "sm" | "md" | "lg"; loading?: boolean }) {
  return (
    <button
      className={clsx(
        "inline-flex select-none items-center justify-center gap-2 rounded-xl font-medium transition-[background,box-shadow,transform,filter] active:scale-[0.98]",
        "disabled:pointer-events-none disabled:opacity-50",
        size === "sm" && "h-8 px-3 text-xs",
        size === "md" && "h-9 px-4 text-sm",
        size === "lg" && "h-11 px-5 text-[15px]",
        variant === "primary" && "bg-accent text-white shadow-[0_1px_0_rgba(255,255,255,0.15)_inset,0_4px_14px_-4px_var(--accent-ring)] hover:brightness-110",
        variant === "secondary" && "border border-line-strong bg-surface text-ink shadow-card hover:bg-surface-2",
        variant === "ghost" && "text-ink-2 hover:bg-surface-2 hover:text-ink",
        className,
      )}
      disabled={loading || rest.disabled}
      {...rest}
    >
      {loading && <Loader2 className="size-4 animate-spin" />}
      {children}
    </button>
  );
}

export function Segmented<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; hint?: string }[] }) {
  return (
    <div className="inline-flex rounded-xl border border-line bg-surface-2 p-1" role="radiogroup">
      {options.map((o) => (
        <button key={o.value} role="radio" aria-checked={value === o.value} title={o.hint} onClick={() => onChange(o.value)}
          className={clsx("inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition-all",
            value === o.value ? "bg-surface text-ink shadow-card ring-1 ring-line" : "text-ink-3 hover:text-ink")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function ChipToggle({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button onClick={onClick} aria-pressed={active}
      className={clsx("inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-medium transition-colors",
        active ? "border-accent/35 bg-accent-soft text-ink" : "border-line text-ink-3 hover:border-line-strong hover:text-ink")}>
      {active && <Check className="size-3 text-accent-ink" />}
      {children}
    </button>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={clsx("skeleton", className)} />;
}

export function ErrorBox({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div className="fade-up flex items-start gap-3 rounded-2xl border border-critical/30 bg-critical/8 px-4 py-3.5 text-sm text-ink">
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-critical" />
      <div>
        <div className="font-medium">Something went wrong</div>
        <div className="text-ink-2">{msg}</div>
      </div>
    </div>
  );
}

export function Empty({ icon, title, children, action }: { icon: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="dots flex flex-col items-center justify-center rounded-2xl border border-dashed border-line-strong px-6 py-16 text-center">
      <div className="mb-4 grid size-14 place-items-center rounded-2xl border border-line bg-surface text-ink-3 shadow-card">{icon}</div>
      <div className="text-[15px] font-semibold text-ink">{title}</div>
      {children && <div className="mt-1.5 max-w-md text-sm leading-relaxed text-ink-3">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

/** 100% stacked bar of class probabilities with 2px surface gaps between segments. */
export function ProbBar({ probs, height = 10, showLabels = false }: { probs: Probs; height?: number; showLabels?: boolean }) {
  return (
    <div>
      <div className="flex w-full gap-[2px] overflow-hidden rounded-[4px]" style={{ height }}>
        {LABELS.map((l) => probs[l] > 0.005 && (
          <div key={l} title={`${cap(l)} ${pct(probs[l], 1)}`} className="transition-[width] duration-500"
            style={{ width: pct(probs[l], 2), background: SENTIMENT_COLOR[l] }} />
        ))}
      </div>
      {showLabels && (
        <div className="mt-2 flex justify-between text-xs text-ink-2 tabular">
          {LABELS.map((l) => (
            <span key={l} className="inline-flex items-center gap-1.5">
              <span className="size-2 rounded-full" style={{ background: SENTIMENT_COLOR[l] }} />
              {cap(l)} <span className="text-ink">{pct(probs[l], 1)}</span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

/** Horizontal meter for one value in [0, 1]. */
export function Meter({ value, color = "var(--accent)", label, right }: { value: number; color?: string; label: ReactNode; right?: ReactNode }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-2 text-xs">
        <span className="truncate text-ink-2">{label}</span>
        <span className="tabular font-medium text-ink">{right ?? pct(value)}</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-surface-3">
        <div className="h-full rounded-full transition-[width] duration-500" style={{ width: pct(Math.min(Math.max(value, 0), 1), 2), background: color }} />
      </div>
    </div>
  );
}

/** Legend for >= 2 series: swatch + name in text ink. */
export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">
      {items.map((i) => (
        <span key={i.label} className="inline-flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm" style={{ background: i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}

/** Aspect term chips; the dot colour repeats the sentiment, the title spells it out. */
export function AspectChips({ aspects }: { aspects: { term: string; label: Label }[] }) {
  if (aspects.length === 0) return <span className="text-xs text-ink-3">–</span>;
  return (
    <div className="flex flex-wrap gap-1">
      {aspects.slice(0, 4).map((a, i) => (
        <span key={i} title={`${a.term}: ${a.label}`} className="inline-flex items-center gap-1 rounded-md bg-surface-2 px-1.5 py-0.5 text-[11px] text-ink-2">
          <span className="size-1.5 rounded-full" style={{ background: SENTIMENT_COLOR[a.label] }} />
          {a.term}
        </span>
      ))}
    </div>
  );
}
