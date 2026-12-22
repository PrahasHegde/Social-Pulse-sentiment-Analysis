import { Columns2, Database, FlaskConical, History, LayoutDashboard, Radio, ScanText } from "lucide-react";

/** Single source of truth for navigation: sidebar, breadcrumb and command palette. */
export const NAV_GROUPS = [
  { title: "Workspace", items: [
    { to: "/", label: "Overview", icon: LayoutDashboard, end: true, hint: "Activity, accuracy and quick actions" },
    { to: "/analyze", label: "Analyze", icon: ScanText, hint: "Deep analysis of one text" },
    { to: "/compare", label: "Compare", icon: Columns2, hint: "Two texts side by side" },
  ] },
  { title: "Insights", items: [
    { to: "/batch", label: "Batch insights", icon: Database, hint: "Upload a CSV, get a dashboard" },
    { to: "/live", label: "Live feeds", icon: Radio, hint: "Bluesky, Hacker News, Reddit" },
    { to: "/history", label: "History", icon: History, hint: "Saved analyses" },
  ] },
  { title: "System", items: [
    { to: "/models", label: "Model lab", icon: FlaskConical, hint: "Benchmark, ablations, latency" },
  ] },
];
export const NAV = NAV_GROUPS.flatMap((g) => g.items);
