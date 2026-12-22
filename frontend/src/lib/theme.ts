import { useCallback, useEffect, useState } from "react";

export type ThemePref = "light" | "dark" | "system";
const KEY = "sp-theme";
const media = () => window.matchMedia("(prefers-color-scheme: dark)");

function resolve(pref: ThemePref): "light" | "dark" {
  return pref === "system" ? (media().matches ? "dark" : "light") : pref;
}

/** Theme preference persisted in localStorage; "system" follows the OS live. */
export function useTheme() {
  const [pref, setPref] = useState<ThemePref>(() => (localStorage.getItem(KEY) as ThemePref) || "system");

  useEffect(() => {
    const apply = () => { document.documentElement.dataset.theme = resolve(pref); };
    apply();
    localStorage.setItem(KEY, pref);
    if (pref !== "system") return;
    const m = media();
    m.addEventListener("change", apply);
    return () => m.removeEventListener("change", apply);
  }, [pref]);

  const cycle = useCallback(() => setPref((p) => (p === "light" ? "dark" : p === "dark" ? "system" : "light")), []);
  return { pref, setPref, cycle, resolved: resolve(pref) };
}
