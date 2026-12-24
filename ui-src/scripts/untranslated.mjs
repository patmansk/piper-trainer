// List interface texts without a German entry:  npm run i18n
// Texts with ${values} are shown with "1" filled in, as a starting point for
// a pattern. Exits 1 when something is missing.
import fs from "node:fs";
import path from "node:path";
import ts from "typescript";

// Not shown, or the same in German.
const SAME = new Set([
  "piper-trainer", "snapshot", "hal-9000", "piper", "system", "none", "upload",
  "url", "media-site", "hf", "https://…/clip.wav", "* 00:10-01:20 (optional)",
  "warm", "continue", "medium", "en-us", "de", "dark", "light", ".onnx",
  ".onnx.json", "aria-label", "mono defval", "muted mono", "chip chip-error",
  "Deutsch", "English", "scratch",
  // two halves of one message, which has a pattern as a whole
  "Apply clean? Clips with findings move to dataset/quarantine/",
  "(nothing is deleted; restore brings them back).",
]);
const TEXT_PROPS = ["children", "title", "placeholder", "aria-label", "help"];

const compile = (src) =>
  ts.transpileModule(src, {
    compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX,
      target: ts.ScriptTarget.ESNext,
      module: ts.ModuleKind.ESNext,
      removeComments: true,
    },
  }).outputText;

const de = await import(
  "data:text/javascript;base64," +
    Buffer.from(compile(fs.readFileSync("src/i18n/de.ts", "utf8"))).toString("base64")
);
const known = (s) =>
  SAME.has(s) || Object.hasOwn(de.exact, s) || de.patterns.some(([re]) => re.test(s));

function visible(node) {
  for (let n = node; n; n = n.parent) {
    if (ts.isPropertyAssignment(n)) {
      return TEXT_PROPS.includes(n.name.text ?? n.name.getText());
    }
    if (ts.isCallExpression(n)) {
      return /^(ask|t|set\w*(Msg|Err|Error|Message))$/.test(n.expression.getText());
    }
    if (ts.isFunctionLike(n)) return false;
  }
  return false;
}

let missing = 0;
for (const f of fs.readdirSync("src", { recursive: true }).sort()) {
  if (!/\.tsx$/.test(f)) continue;
  const js = compile(fs.readFileSync(path.join("src", f), "utf8"));
  const file = ts.createSourceFile("a.js", js, ts.ScriptTarget.ESNext, true);
  const visit = (n) => {
    let s = null;
    if (ts.isStringLiteral(n) || ts.isNoSubstitutionTemplateLiteral(n)) s = n.text;
    else if (ts.isTemplateExpression(n)) {
      s = n.head.text + n.templateSpans.map((p) => "1" + p.literal.text).join("");
    }
    // a condition compares values, it shows nothing
    const compared =
      ts.isBinaryExpression(n.parent ?? n) &&
      /^[!=]==?$/.test(n.parent.operatorToken.getText());
    if (s !== null && !compared && visible(n.parent)) {
      for (const l of s.split("\n")) {
        const text = l.trim().replace(/\s+/g, " ");
        if (/[a-z]{2}/i.test(text) && !known(text)) {
          missing++;
          console.log(`${f}: ${JSON.stringify(text)}`);
        }
      }
    }
    if (!ts.isTemplateExpression(n)) ts.forEachChild(n, visit);
  };
  visit(file);
}
console.log(missing ? `${missing} texts without a German entry` : "all texts translated");
process.exitCode = missing ? 1 : 0;
