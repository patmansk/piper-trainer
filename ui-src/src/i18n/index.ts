import { exact, patterns } from "./de";

// German UI. The source keeps its English texts; this module translates
// them on the way to the DOM (see jsx-runtime.ts), so pages need no markup
// and a missing entry simply shows English. Server messages take the same
// path. `npm run i18n` lists texts without an entry.

export type Lang = "en" | "de";
const KEY = "ptt-lang";

function initial(): Lang {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "en" || saved === "de") return saved;
  } catch {
    // storage unavailable — fall through to the browser's language
  }
  return navigator.language.startsWith("de") ? "de" : "en";
}

export const lang: Lang = initial();

export function setLang(l: Lang): void {
  try {
    localStorage.setItem(KEY, l);
  } catch {
    // not remembered, still switched for this visit by the reload below
  }
  location.reload();
}

function line(s: string): string {
  const core = s.trim().replace(/\s+/g, " ");
  if (core === "" || !/[a-z]/i.test(core)) return s;
  let out = Object.hasOwn(exact, core) ? exact[core] : undefined;
  if (out === undefined) {
    for (const [re, to] of patterns) {
      const m = re.exec(core);
      if (m) {
        out = typeof to === "string" ? to.replace(/\$(\d)/g, (_, n) => m[+n] ?? "") : to(m, t);
        break;
      }
    }
  }
  if (out === undefined) return s;
  // Spaces around a fragment separate it from its neighbours.
  return (/^\s/.test(s) ? " " : "") + out + (/\s$/.test(s) ? " " : "");
}

export function t(s: string): string {
  if (lang === "en") return s;
  return s.includes("\n") ? s.split("\n").map(line).join("\n") : line(s);
}

export const ask = (message: string): boolean => window.confirm(t(message));
