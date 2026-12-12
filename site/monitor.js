// A browser port of `silent-rag-monitor check` (src/silent_rag/monitor.py). It reads a baseline
// written by `fit` (and optionally `burnin`) plus a log, and scores consecutive windows with the
// same score checks and thresholds. Nothing is uploaded; everything runs in the page.
// tests/check_monitor_js.mjs compares it with the Python monitor on the same files.

const DEPTH = 10;
const EPS = 1e-4; // PSI's floor on bin proportions, as in detect/psi.py
const BINS = 10;

// -- logs --------------------------------------------------------------------------------------

export function parseLog(text, { distances = false, source = "log" } = {}) {
  const rows = [];
  const trimmed = text.trim();
  if (!trimmed) throw new Error(`${source}: empty`);
  if (trimmed.startsWith("[")) {
    let arr;
    try { arr = JSON.parse(trimmed); } catch (e) { throw new Error(`${source}: not valid JSON`); }
    arr.forEach((r, i) => rows.push(asRow(r, `${source}: item ${i + 1}`, i)));
  } else {
    trimmed.split(/\r?\n/).forEach((line, n) => {
      if (!line.trim()) return;
      let r;
      try { r = JSON.parse(line); } catch (e) { throw new Error(`${source}:${n + 1}: not valid JSON`); }
      rows.push(asRow(r, `${source}:${n + 1}`, rows.length));
    });
  }
  return makeLog(rows, distances, source);
}

function asRow(r, where, i) {
  if (Array.isArray(r)) return { id: String(i), scores: r, time: null };
  if (!r || typeof r !== "object" || !Array.isArray(r.scores)) throw new Error(`${where}: each line needs a \`scores\` list`);
  return { id: String(r.query_id ?? i), scores: r.scores, time: r.time ?? null };
}

function makeLog(rows, distances, source) {
  if (!rows.length) throw new Error(`${source}: no queries`);
  const scores = rows.map((r, i) => {
    const s = r.scores.slice(0, DEPTH).map(Number);
    if (r.scores.length < DEPTH) throw new Error(`${source}: query ${i + 1} has ${r.scores.length} scores, the checks need the top ${DEPTH}`);
    if (!s.every(Number.isFinite)) throw new Error(`${source}: query ${i + 1} has a non-finite score in its top ${DEPTH}`);
    const t = distances ? s.map((x) => -x) : s;
    for (let j = 1; j < DEPTH; j++) {
      if (t[j] - t[j - 1] > 1e-6) {
        throw new Error(`${source}: query ${i + 1} isn't sorted ${distances ? "low to high (distances)" : "high to low"}`
          + (distances ? "" : "; if these are distances, tick “scores are distances”"));
      }
    }
    return t;
  });
  return { ids: rows.map((r) => r.id), scores, times: rows.map((r) => r.time) };
}

// -- features (detect/features.py) ------------------------------------------------------------

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

function features(top) {
  const m = mean(top);
  const std = Math.sqrt(mean(top.map((x) => (x - m) ** 2)));
  const gap = top[0] - top[1];
  const margin = top[0] - m;
  return { top1: top[0], gap, mean10: m, std10: std, margin, gap_z: std > 0 ? gap / std : 0, margin_z: std > 0 ? margin / std : 0 };
}

const featureValues = (scores, f) => scores.map((s) => features(s)[f]);

// numpy.quantile, default linear interpolation
function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// numpy.searchsorted(edges, v, side="right"): how many edges are <= v
function binOf(edges, v) {
  let lo = 0, hi = edges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (edges[mid] <= v) lo = mid + 1; else hi = mid;
  }
  return lo;
}

function proportions(edges, values) {
  const counts = new Array(edges.length + 1).fill(0);
  values.forEach((v) => { counts[binOf(edges, v)] += 1; });
  return counts.map((c) => Math.max(c / values.length, EPS));
}

// -- checks (detect/qpp.py, ks.py, psi.py) ----------------------------------------------------

function makeCheck(name, reference) {
  const m = /^(qpp|ks|psi)_(.+)$/.exec(name);
  const qppFeature = { qpp_max: "top1", qpp_gap: "gap", qpp_nqc: "std10" }[name];
  if (!m) throw new Error(`this page can't run the check ${name}`);
  const kind = m[1];
  const feature = kind === "qpp" ? qppFeature : m[2];
  if (!feature || !(feature in features(reference[0]))) throw new Error(`this page can't run the check ${name}`);
  const ref = featureValues(reference, feature);

  if (kind === "qpp") {
    const refMean = mean(ref);
    return (window) => refMean - mean(featureValues(window, feature));
  }
  if (kind === "ks") {
    const a = [...ref].sort((x, y) => x - y);
    return (window) => {
      const b = featureValues(window, feature).sort((x, y) => x - y);
      let i = 0, j = 0, d = 0;
      while (i < a.length && j < b.length) {
        const v = Math.min(a[i], b[j]);
        while (i < a.length && a[i] <= v) i++;
        while (j < b.length && b[j] <= v) j++;
        d = Math.max(d, Math.abs(i / a.length - j / b.length));
      }
      return d;
    };
  }
  const sorted = [...ref].sort((x, y) => x - y);
  const edges = [];
  for (let k = 1; k < BINS; k++) {
    const e = quantile(sorted, k / BINS);
    if (!edges.length || e !== edges[edges.length - 1]) edges.push(e);
  }
  const expected = proportions(edges, ref);
  return (window) => {
    const actual = proportions(edges, featureValues(window, feature));
    return actual.reduce((s, a, k) => s + (a - expected[k]) * Math.log(a / expected[k]), 0);
  };
}

// -- the monitor ------------------------------------------------------------------------------

export function loadBaseline(text) {
  let d;
  try { d = JSON.parse(text); } catch (e) { throw new Error("the baseline isn't valid JSON"); }
  if (!d || d.format !== "silent-rag-monitor/1") throw new Error("that file isn't a silent-rag baseline (made by `silent-rag fit`)");
  const reference = d.reference_scores.map((r) => r.slice(0, DEPTH));
  const checks = Object.fromEntries(Object.keys(d.thresholds).map((n) => [n, makeCheck(n, reference)]));
  return {
    window: d.window, falseAlarm: d.false_alarm, thresholds: d.thresholds, top1Noise: d.top1_noise ?? 0,
    referenceTop1: mean(reference.map((r) => r[0])), checks, meta: d.meta || {},
    burnedIn: Boolean(d.meta && d.meta.burn_in),
  };
}

export function check(monitor, log) {
  const w = monitor.window;
  if (log.scores.length < w) throw new Error(`the log has ${log.scores.length} queries, fewer than one window of ${w}`);
  const out = [];
  for (let start = 0; start + w <= log.scores.length; start += w) {
    const win = log.scores.slice(start, start + w);
    const scores = Object.fromEntries(Object.entries(monitor.checks).map(([n, f]) => [n, f(win)]));
    const alarms = Object.fromEntries(Object.keys(scores).map((n) => [n, scores[n] > monitor.thresholds[n]]));
    const top1Change = mean(win.map((s) => s[0])) - monitor.referenceTop1;
    out.push({
      start, end: start + w, firstTime: log.times[start], lastTime: log.times[start + w - 1],
      scores, alarms, alarm: Object.values(alarms).some(Boolean), top1Change,
      reading: interpret(alarms, top1Change, monitor.top1Noise),
    });
  }
  return { windows: out, leftover: log.scores.length - out.length * w };
}

// the same three readings as monitor.interpret
export function interpret(alarms, top1Change, noise = 0) {
  if (!Object.values(alarms).some(Boolean)) return "No alarm.";
  if (alarms.qpp_max || top1Change < -noise) {
    return "Top scores fell. In the benchmark this came from a partial embedding-model upgrade "
      + "(part of the index re-embedded with another model) or a chunking change. A shift in what "
      + "users ask, or an intended switch to a model whose scores sit lower, does it too.";
  }
  if (top1Change > noise) {
    return "Scores rose. In the benchmark the large rises came from documents indexed without "
      + "normalization, which outrank everything else. An intended switch to a model whose scores "
      + "sit higher does it too, harmlessly. qpp_max can't see either: it only alarms when scores fall.";
  }
  return "The score distribution changed. In the benchmark this came from model changes, "
    + "including an intended full switch, which is harmless, and from shifts in what users ask.";
}
