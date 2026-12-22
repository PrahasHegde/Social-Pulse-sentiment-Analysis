import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { BookOpen, CornerDownLeft, Database, Monitor, Moon, Search, Sparkles, Sun, Zap } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { api } from "@/api/client";
import { Kbd } from "@/components/ui";
import { NAV } from "@/lib/nav";
import type { ThemePref } from "@/lib/theme";

type Command = { id: string; group: string; label: string; hint?: string; icon: ReactNode; keywords?: string; run: () => void };

/** Ctrl+K palette: jump to any page or run an action without touching the mouse. */
export function CommandPalette({ open, onClose, setTheme }: { open: boolean; onClose: () => void; setTheme: (t: ThemePref) => void }) {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const examples = useQuery({ queryKey: ["examples"], queryFn: api.examples, enabled: open, staleTime: Infinity });

  const commands = useMemo<Command[]>(() => {
    const go = (to: string, state?: unknown) => () => navigate(to, { state });
    return [
      ...NAV.map((n) => ({ id: `nav-${n.to}`, group: "Go to", label: n.label, hint: n.hint, icon: <n.icon className="size-4" />, run: go(n.to) })),
      ...(examples.data ?? []).map((ex) => ({
        id: `ex-${ex.title}`, group: "Try an example", label: `Analyze: ${ex.title}`, hint: ex.text.slice(0, 70) + (ex.text.length > 70 ? "…" : ""),
        icon: <Sparkles className="size-4" />, keywords: ex.text, run: go("/analyze", { text: ex.text, autorun: true }),
      })),
      { id: "demo", group: "Actions", label: "Open the demo dataset in Batch insights", icon: <Database className="size-4" />, keywords: "csv sample upload", run: go("/batch", { sample: true }) },
      {
        id: "warm", group: "Actions", label: "Warm up all models", hint: "Load all 8 models now so the first analysis is fast", icon: <Zap className="size-4" />, keywords: "preload",
        run: () => toast.promise(api.warmup().then(() => qc.invalidateQueries({ queryKey: ["health"] })), {
          loading: "Loading all models into memory…", success: "All models are warm.", error: (e: Error) => `Warm-up failed: ${e.message}` }),
      },
      { id: "docs", group: "Actions", label: "Open API documentation", hint: "Interactive OpenAPI docs", icon: <BookOpen className="size-4" />, keywords: "swagger openapi", run: () => window.open("/docs", "_blank") },
      { id: "t-light", group: "Theme", label: "Light theme", icon: <Sun className="size-4" />, keywords: "appearance", run: () => setTheme("light") },
      { id: "t-dark", group: "Theme", label: "Dark theme", icon: <Moon className="size-4" />, keywords: "appearance", run: () => setTheme("dark") },
      { id: "t-system", group: "Theme", label: "Match system theme", icon: <Monitor className="size-4" />, keywords: "appearance auto", run: () => setTheme("system") },
    ];
  }, [examples.data, navigate, qc, setTheme]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter((c) => q.split(/\s+/).every((w) => `${c.label} ${c.hint ?? ""} ${c.keywords ?? ""} ${c.group}`.toLowerCase().includes(w)));
  }, [commands, query]);

  useEffect(() => { if (open) { setQuery(""); setActive(0); setTimeout(() => inputRef.current?.focus(), 0); } }, [open]);
  useEffect(() => { setActive(0); }, [query]);
  useEffect(() => { listRef.current?.querySelector(`[data-idx="${active}"]`)?.scrollIntoView({ block: "nearest" }); }, [active]);

  if (!open) return null;
  const exec = (c?: Command) => { if (!c) return; onClose(); c.run(); };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(a + 1, filtered.length - 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
    else if (e.key === "Enter") { e.preventDefault(); exec(filtered[active]); }
    else if (e.key === "Escape") onClose();
  };

  let lastGroup = "";
  return (
    <div className="fixed inset-0 z-[60] flex items-start justify-center px-4 pt-[12vh]" role="dialog" aria-modal="true" aria-label="Command palette">
      <div className="fade-in absolute inset-0 bg-black/45 backdrop-blur-sm" onClick={onClose} />
      <div className="pop-in relative w-full max-w-xl overflow-hidden rounded-2xl border border-line-strong bg-surface shadow-pop" onKeyDown={onKey}>
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="size-4 text-ink-3" />
          <input ref={inputRef} value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search pages, examples and actions…"
            className="h-14 flex-1 bg-transparent text-[15px] text-ink placeholder:text-ink-3 focus:outline-none" />
          <Kbd>Esc</Kbd>
        </div>
        <div ref={listRef} className="max-h-[50vh] overflow-y-auto p-2">
          {filtered.length === 0 && <div className="px-3 py-10 text-center text-sm text-ink-3">No results for "{query}"</div>}
          {filtered.map((c, i) => {
            const header = c.group !== lastGroup ? (lastGroup = c.group) : null;
            return (
              <div key={c.id}>
                {header && <div className="px-3 pb-1 pt-3 text-[11px] font-semibold uppercase tracking-wider text-ink-3">{header}</div>}
                <button data-idx={i} onMouseMove={() => setActive(i)} onClick={() => exec(c)}
                  className={clsx("flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left", i === active ? "bg-accent-soft" : "")}>
                  <span className={clsx("grid size-8 shrink-0 place-items-center rounded-lg border", i === active ? "border-accent/25 bg-surface text-accent-ink" : "border-line bg-surface-2 text-ink-3")}>{c.icon}</span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium text-ink">{c.label}</span>
                    {c.hint && <span className="block truncate text-xs text-ink-3">{c.hint}</span>}
                  </span>
                  {i === active && <CornerDownLeft className="size-4 text-ink-3" />}
                </button>
              </div>
            );
          })}
        </div>
        <div className="flex items-center gap-4 border-t border-line bg-surface-2/60 px-4 py-2 text-[11px] text-ink-3">
          <span className="inline-flex items-center gap-1"><Kbd>↑</Kbd><Kbd>↓</Kbd> navigate</span>
          <span className="inline-flex items-center gap-1"><Kbd>Enter</Kbd> select</span>
          <span className="ml-auto inline-flex items-center gap-1"><Kbd>Ctrl</Kbd><Kbd>K</Kbd> toggle</span>
        </div>
      </div>
    </div>
  );
}
