import type { Label } from "@/api/types";

export const LABELS: Label[] = ["negative", "neutral", "positive"];

/** CSS variable for each sentiment, so charts follow the active theme. */
export const SENTIMENT_COLOR: Record<Label, string> = {
  negative: "var(--neg)",
  neutral: "var(--neu)",
  positive: "var(--pos)",
};

/** Categorical slots in fixed order; never cycled (fold extras into "Other"). */
export const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)"];

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const signed = (v: number, digits = 1) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}`;
export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1).replace(/_/g, " ");
export const compact = (n: number) => new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n);

/** The API stores naive UTC timestamps; without a zone marker the browser would read them as local time. */
export function parseServerDate(iso: string): Date {
  return new Date(/(Z|[+-]\d\d:?\d\d)$/.test(iso) ? iso : `${iso}Z`);
}

export function relativeTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const diff = (Date.now() - parseServerDate(iso).getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)}d ago`;
  return parseServerDate(iso).toLocaleDateString();
}

/** Net Sentiment Score from label counts, -100..+100. */
export function nss(counts: Partial<Record<Label, number>>): number {
  const total = (counts.positive ?? 0) + (counts.neutral ?? 0) + (counts.negative ?? 0);
  return total ? (100 * ((counts.positive ?? 0) - (counts.negative ?? 0))) / total : 0;
}

/** Split text into highlighted / plain segments for the given [start, end) spans. */
export function segments(text: string, spans: { start: number; end: number; key: string }[]) {
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  const out: { text: string; key?: string }[] = [];
  let cursor = 0;
  for (const s of sorted) {
    if (s.start < cursor) continue;
    if (s.start > cursor) out.push({ text: text.slice(cursor, s.start) });
    out.push({ text: text.slice(s.start, s.end), key: s.key });
    cursor = s.end;
  }
  if (cursor < text.length) out.push({ text: text.slice(cursor) });
  return out;
}
