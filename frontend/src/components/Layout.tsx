import { type UseQueryResult, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronsLeft, ChevronsRight, Cpu, Menu, Monitor, Moon, Plus, Search, Sun, X, Zap } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { Toaster, toast } from "sonner";
import { api } from "@/api/client";
import type { Health } from "@/api/types";
import { CommandPalette } from "@/components/CommandPalette";
import { Button, Kbd } from "@/components/ui";
import { NAV, NAV_GROUPS } from "@/lib/nav";
import { useTheme } from "@/lib/theme";



function currentPage(pathname: string) {
  return [...NAV].sort((a, b) => b.to.length - a.to.length).find((n) => (n.to === "/" ? pathname === "/" : pathname.startsWith(n.to)));
}

export function Layout() {
  const theme = useTheme();
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("sp-sidebar") === "collapsed");
  const [drawer, setDrawer] = useState(false);
  const [palette, setPalette] = useState(false);
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 15000, retry: false });

  useEffect(() => { localStorage.setItem("sp-sidebar", collapsed ? "collapsed" : "open"); }, [collapsed]);
  useEffect(() => { setDrawer(false); window.scrollTo({ top: 0 }); }, [pathname]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((v) => !v); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const page = currentPage(pathname);
  const ThemeIcon = theme.pref === "light" ? Sun : theme.pref === "dark" ? Moon : Monitor;

  return (
    <div className="flex min-h-screen">
      {/* Sidebar: fixed rail on desktop, drawer on mobile */}
      {drawer && <div className="fade-in fixed inset-0 z-40 bg-black/40 backdrop-blur-sm md:hidden" onClick={() => setDrawer(false)} />}
      <aside className={clsx(
        "fixed inset-y-0 left-0 z-50 flex flex-col border-r border-line bg-surface/80 backdrop-blur-xl transition-[width,transform] duration-200",
        "md:sticky md:top-0 md:h-screen md:translate-x-0",
        drawer ? "translate-x-0" : "-translate-x-full",
        collapsed ? "w-[72px]" : "w-64",
      )}>
        <div className={clsx("flex h-16 items-center gap-3 px-4", collapsed && "justify-center px-0")}>
          <Link to="/" className="flex items-center gap-3">
            <img src="/favicon.svg" alt="" className="size-9 rounded-[10px] shadow-[0_4px_14px_-4px_var(--accent-ring)]" />
            {!collapsed && (
              <div className="leading-tight">
                <div className="text-[15px] font-semibold tracking-[-0.01em] text-ink">Social Pulse</div>
                <div className="text-[11px] text-ink-3">Sentiment intelligence</div>
              </div>
            )}
          </Link>
          <button className="ml-auto text-ink-3 md:hidden" aria-label="Close menu" onClick={() => setDrawer(false)}><X className="size-5" /></button>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-3">
          {NAV_GROUPS.map((g) => (
            <div key={g.title}>
              {!collapsed ? <div className="mb-1.5 px-3 text-[11px] font-semibold uppercase tracking-wider text-ink-3/80">{g.title}</div>
                : <div className="mx-auto mb-2 h-px w-6 bg-line" />}
              <div className="space-y-0.5">
                {g.items.map(({ to, label, icon: Icon, end }) => (
                  <NavLink key={to} to={to} end={end} title={collapsed ? label : undefined} className={({ isActive }) => clsx(
                    "group relative flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition-colors",
                    collapsed && "justify-center px-0",
                    isActive ? "bg-accent-soft font-medium text-ink" : "text-ink-2 hover:bg-surface-2 hover:text-ink")}>
                    {({ isActive }) => (
                      <>
                        {isActive && <span className="absolute left-0 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-r-full bg-accent" />}
                        <Icon className={clsx("size-[18px] shrink-0", isActive ? "text-accent-ink" : "text-ink-3 group-hover:text-ink-2")} />
                        {!collapsed && label}
                      </>
                    )}
                  </NavLink>
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="space-y-2 border-t border-line p-3">
          <SystemStatus collapsed={collapsed} health={health} />
          <button onClick={() => setCollapsed((c) => !c)}
            className={clsx("hidden w-full items-center gap-2 rounded-lg px-3 py-1.5 text-xs text-ink-3 hover:bg-surface-2 hover:text-ink md:flex", collapsed && "justify-center px-0")}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}>
            {collapsed ? <ChevronsRight className="size-4" /> : <><ChevronsLeft className="size-4" /> Collapse</>}
          </button>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="sticky top-0 z-30 flex h-16 items-center gap-3 border-b border-line bg-page/70 px-4 backdrop-blur-xl md:px-8">
          <button className="text-ink-2 md:hidden" aria-label="Open menu" onClick={() => setDrawer(true)}><Menu className="size-5" /></button>
          <div className="flex min-w-0 items-center gap-2 text-sm">
            <span className="hidden text-ink-3 sm:inline">Social Pulse</span>
            <span className="hidden text-ink-3/60 sm:inline">/</span>
            <span className="truncate font-medium text-ink">{page?.label ?? "Page"}</span>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <button onClick={() => setPalette(true)}
              className="flex h-9 items-center gap-2 rounded-xl border border-line bg-surface px-3 text-sm text-ink-3 shadow-card transition-colors hover:border-line-strong hover:text-ink-2 sm:w-64">
              <Search className="size-4" />
              <span className="hidden sm:inline">Search or jump to…</span>
              <span className="ml-auto hidden items-center gap-0.5 sm:flex"><Kbd>Ctrl</Kbd><Kbd>K</Kbd></span>
            </button>
            <button onClick={theme.cycle} title={`Theme: ${theme.pref} (click to change)`} aria-label="Change theme"
              className="grid size-9 place-items-center rounded-xl border border-line bg-surface text-ink-2 shadow-card hover:text-ink">
              <ThemeIcon className="size-4" />
            </button>
            {pathname !== "/analyze" && (
              <Link to="/analyze" className="hidden sm:block">
                <Button size="md"><Plus className="size-4" /> New analysis</Button>
              </Link>
            )}
          </div>
        </header>

        {health.isError && (
          <div className="border-b border-critical/25 bg-critical/8 px-4 py-2.5 text-sm text-ink md:px-8">
            Can't reach the API. Start it with <code className="rounded bg-surface-3 px-1.5 py-0.5 font-mono text-xs">uvicorn app.main:app --reload</code> inside <code className="rounded bg-surface-3 px-1.5 py-0.5 font-mono text-xs">backend/</code>.
          </div>
        )}
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 md:px-8 md:py-8">
          <div key={pathname} className="fade-up"><Outlet /></div>
        </main>
      </div>

      <CommandPalette open={palette} onClose={() => setPalette(false)} setTheme={theme.setPref} />
      <Toaster theme={theme.resolved} position="bottom-right" closeButton
        toastOptions={{ style: { background: "var(--surface)", color: "var(--ink)", border: "1px solid var(--border-strong)", borderRadius: 14, boxShadow: "var(--shadow-pop)" } }} />
    </div>
  );
}

function SystemStatus({ collapsed, health }: { collapsed: boolean; health: UseQueryResult<Health> }) {
  const qc = useQueryClient();
  const warm = useMutation({
    mutationFn: api.warmup,
    onMutate: () => toast.loading("Loading all models into memory…", { id: "warm" }),
    onSuccess: () => { toast.success("All models are warm. Analyses are now fast.", { id: "warm" }); qc.invalidateQueries({ queryKey: ["health"] }); },
    onError: (e) => toast.error(`Warm-up failed: ${(e as Error).message}`, { id: "warm" }),
  });
  const ok = health.isSuccess, err = health.isError;
  const dot = <span className={clsx("relative flex size-2.5", ok ? "text-good" : err ? "text-critical" : "text-warning")}>
    {ok && <span className="absolute inline-flex size-full animate-ping rounded-full bg-current opacity-40" />}
    <span className="relative inline-flex size-2.5 rounded-full bg-current" />
  </span>;
  if (collapsed) return <div className="flex justify-center py-2" title={ok ? "API online" : "API offline"}>{dot}</div>;

  const loaded = health.data?.models_loaded.length ?? 0, total = health.data?.models_total ?? 8;
  return (
    <div className="rounded-xl border border-line bg-surface-2/60 p-3">
      <div className="flex items-center gap-2 text-xs font-medium text-ink">
        {dot}
        {ok ? "API online" : err ? "API offline" : "Connecting…"}
        {ok && <span className="ml-auto inline-flex items-center gap-1 text-ink-3"><Cpu className="size-3" />{health.data.device.toUpperCase()}</span>}
      </div>
      {ok && (
        <>
          <div className="mt-2.5 flex justify-between text-[11px] text-ink-3"><span>Models in memory</span><span className="tabular text-ink-2">{loaded}/{total}</span></div>
          <div className="mt-1 h-1 rounded-full bg-surface-3"><div className="h-full rounded-full bg-accent transition-[width] duration-700" style={{ width: `${(loaded / total) * 100}%` }} /></div>
          {loaded < total && (
            <button onClick={() => warm.mutate()} disabled={warm.isPending}
              className="mt-2.5 inline-flex items-center gap-1 text-[11px] font-medium text-accent-ink hover:underline disabled:opacity-60">
              <Zap className="size-3" /> {warm.isPending ? "Warming up…" : "Warm up now"}
            </button>
          )}
        </>
      )}
    </div>
  );
}

export function PageHeader({ title, subtitle, action, eyebrow }: { title: string; subtitle: string; action?: React.ReactNode; eyebrow?: string }) {
  return (
    <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
      <div>
        {eyebrow && <div className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-accent-ink">{eyebrow}</div>}
        <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.025em] text-ink">{title}</h1>
        <p className="mt-1.5 max-w-2xl text-[15px] leading-relaxed text-ink-2">{subtitle}</p>
      </div>
      {action}
    </div>
  );
}
