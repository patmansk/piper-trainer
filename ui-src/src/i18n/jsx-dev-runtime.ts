import * as rt from "react/jsx-dev-runtime";
import { localize } from "./jsx-runtime";

export type { JSX } from "react";
export const Fragment = rt.Fragment;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const jsxDEV = (type: any, props: any, ...rest: any[]) =>
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (rt as any).jsxDEV(type, localize(type, props), ...rest);
