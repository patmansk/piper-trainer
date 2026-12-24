// Drop-in JSX runtime (tsconfig: jsxImportSource) that translates the texts
// of DOM elements. Components are left alone: whatever they render ends up
// in a DOM element anyway. Mark user data with translate="no".
import * as rt from "react/jsx-runtime";
import { lang, t } from "./index";

export type { JSX } from "react";
export const Fragment = rt.Fragment;

const ATTRS = ["title", "placeholder", "aria-label", "alt"] as const;
const VERBATIM = new Set(["pre", "textarea", "code", "style", "script"]);

type Props = Record<string, unknown>;

export function localize(type: unknown, props: Props): Props {
  if (lang === "en") return props;
  const host = typeof type === "string";
  if (!host && type !== Fragment) return props;
  if (props.translate === "no" || (host && VERBATIM.has(type as string))) {
    return props;
  }
  const out: Props = { ...props };
  const kids = props.children;
  if (typeof kids === "string") out.children = t(kids);
  else if (Array.isArray(kids)) {
    out.children = kids.map((k) => (typeof k === "string" ? t(k) : k));
  }
  if (host) {
    for (const a of ATTRS) {
      const v = props[a];
      if (typeof v === "string") out[a] = t(v);
    }
  }
  return out;
}

export const jsx: typeof rt.jsx = (type, props, key) =>
  rt.jsx(type, localize(type, props as Props), key);
export const jsxs: typeof rt.jsxs = (type, props, key) =>
  rt.jsxs(type, localize(type, props as Props), key);
