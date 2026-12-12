// Checks the page's port of the monitor (site/monitor.js) against the Python monitor:
//   silent-rag-monitor check --log LOG --baseline BASE --json > expected.json
//   node tests/check_monitor_js.mjs BASE LOG expected.json [--distances]
// Exits 1 if any window's score differs by more than 1e-9 or any alarm differs.
import { readFileSync } from "node:fs";

const src = readFileSync(new URL("../site/monitor.js", import.meta.url), "utf8");
const { loadBaseline, parseLog, check } = await import(`data:text/javascript,${encodeURIComponent(src)}`);

const [base, log, expected] = process.argv.slice(2);
const distances = process.argv.includes("--distances");
const m = loadBaseline(readFileSync(base, "utf8"));
const got = check(m, parseLog(readFileSync(log, "utf8"), { distances }));
const want = JSON.parse(readFileSync(expected, "utf8"));

let worst = 0, bad = 0;
if (got.windows.length !== want.windows.length || got.leftover !== want.leftover_queries) {
  console.error(`window count ${got.windows.length} vs ${want.windows.length}`);
  process.exit(1);
}
want.windows.forEach((w, i) => {
  const g = got.windows[i];
  for (const [n, v] of Object.entries(w.scores)) {
    worst = Math.max(worst, Math.abs(g.scores[n] - v));
    if (g.alarms[n] !== w.alarms[n]) bad++;
  }
  if (g.reading !== w.reading) bad++;
  worst = Math.max(worst, Math.abs(g.top1Change - w.top1_change));
});
console.log(`${got.windows.length} windows, ${Object.keys(m.checks).length} checks: largest difference ${worst.toExponential(2)}, ${bad} mismatched alarms or readings`);
process.exit(worst > 1e-9 || bad ? 1 : 0);
