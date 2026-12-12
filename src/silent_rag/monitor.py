"""Monitor your own retrieval logs with the benchmark's cheap checks.

The benchmark measures which label-free checks catch which failures. This module runs
those checks on a team's own traffic: no relevance labels, no model, no API key. All it
needs per query is the similarity scores of the top 10 results.

    silent-rag fit    --log good_week.jsonl --out baseline.json
    silent-rag burnin --log first_hours.jsonl --baseline baseline.json   # optional
    silent-rag check  --log today.jsonl --baseline baseline.json [--html report.html]
    silent-rag judge  --log today.jsonl --baseline baseline.json       # optional, see judge.py
    silent-rag demo                              # real NFCorpus logs, broken on purpose

From Python, the same steps without files:

    from silent_rag import Monitor
    m = Monitor.fit(good_week_scores)            # a list of per-query top-10 score lists
    m.burn_in(first_clean_scores)                # optional
    for w in m.check(today_scores): print(w.alarm, w.reading())

Log format: JSON Lines, one object per query, in the order the queries arrived:

    {"query_id": "q1", "scores": [0.71, 0.69, 0.66, ...]}

`scores` are the top-k similarity scores (k >= 10, higher = more similar, sorted high to
low). Extra fields are ignored, except an optional `time`, which is only used to label
windows. A parquet or CSV file with `query_id` and `scores` columns works too. If your
vector store returns distances (lower = closer), pass --distances and the scores are
negated.

fit splits the known-good log in two at random. One half is the reference every check
compares against. The other half sets each alarm threshold: the check is run on
`calibration_windows` random windows of `window` queries from it, and the threshold is
the score that `false_alarm` of those windows exceed, the rule the benchmark used.
check cuts the new log into consecutive windows of `window` queries
and reports which checks alarm in each.

Three checks by default, chosen from the benchmark's held-out results:
- qpp_max: the mean top-1 score fell. Caught partial embedding-model upgrades (AUROC
  0.91-0.96 on six held-out datasets) and chunking changes. One-sided: it can't see a failure that
  raises scores.
- ks_top1: the distribution of top-1 scores changed, in either direction.
- psi_mean10: the distribution of the mean top-10 score changed. With ks_top1, caught
  every harmful window of the missing-normalization failure, which raises scores.

An alarm means the scores look different from the baseline. It doesn't prove answers got
worse: a full, intended model switch and a shift in what users ask set them off too. Treat an
alarm as the trigger for a quality check (`silent-rag judge`, or a person), not as the verdict.

burnin re-centres the thresholds on the first clean windows of live traffic: each threshold
becomes the median of the check on those windows plus the distance from the median to the
threshold that fit found. On NFCorpus (the benchmark's development set) this cut the worst deployment's false
alarms from 13-80% to 10-23% across the score checks, with the mean near 5%. The burn-in has
to be clean: a failure already under way raises the level and hides itself.

Thresholds hold for the setup they were fit on: same model, same index, same k, same
window size. Refit after an intended change.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from silent_rag.detect import ks, psi, qpp  # noqa: F401  (registers the score checks)
from silent_rag.detect.base import REGISTRY
from silent_rag.detect.features import DEPTH, FeatureDrift, Permutation
from silent_rag.types import Observation

FORMAT = "silent-rag-monitor/1"
DEFAULT_CHECKS = ("qpp_max", "ks_top1", "psi_mean10")
WINDOW = 100
FALSE_ALARM = 0.05
CALIBRATION_WINDOWS = 500
# below this many queries per half, a 5% threshold rests on too few distinct windows
MIN_QUERIES_PER_HALF = 5 * WINDOW
# burn-in: 10 windows did as well as 20 on NFCorpus; 5 was noticeably worse
BURN_IN_WINDOWS = 10
MIN_BURN_IN_WINDOWS = 5


def available_checks() -> list[str]:
    """Checks that need nothing but the top-10 scores: the score-feature detectors,
    without the permutation-test variants (their score is 1 - p, already a threshold)."""
    return sorted(
        name for name, cls in REGISTRY.items()
        if issubclass(cls, FeatureDrift) and not issubclass(cls, Permutation)
    )


@dataclass
class Log:
    query_ids: list[str]
    scores: np.ndarray  # (n_queries, 10), high to low
    times: list[str | None] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.query_ids)

    def observation(self, idx) -> Observation:
        idx = np.asarray(idx)
        return Observation(
            query_ids=[self.query_ids[i] for i in idx],
            query_embeddings=np.zeros((len(idx), 0), dtype=np.float32),
            topk_ids=[[] for _ in idx],
            topk_scores=self.scores[idx],
        )


def make_log(scores, query_ids=None, times=None, distances: bool = False, source: str = "scores") -> Log:
    """Validate a score matrix (or a list of per-query score lists) into a Log."""
    rows = [np.asarray(s, dtype=float).ravel() for s in scores]
    if not rows:
        raise ValueError(f"{source}: no queries")
    for i, row in enumerate(rows):
        where = f"{source}: query {i + 1}"
        if len(row) < DEPTH:
            raise ValueError(f"{where} has {len(row)} scores, the checks need the top {DEPTH}")
        if not np.isfinite(row[:DEPTH]).all():
            raise ValueError(f"{where} has a non-finite score in its top {DEPTH}")
    top = np.stack([row[:DEPTH] for row in rows])
    if distances:
        top = -top
    bad = np.flatnonzero((np.diff(top, axis=1) > 1e-6).any(axis=1))
    if len(bad):
        order = "low to high (distances)" if distances else "high to low"
        raise ValueError(f"{source}: query {bad[0] + 1} isn't sorted {order}; "
                         + ("" if distances else "if these are distances, pass --distances"))
    ids = [str(q) for q in query_ids] if query_ids is not None else [str(i) for i in range(len(rows))]
    if len(ids) != len(rows):
        raise ValueError(f"{source}: {len(ids)} query ids for {len(rows)} score rows")
    times = list(times) if times is not None else [None] * len(rows)
    return Log(ids, top, times)


def read_log(path: str | Path, distances: bool = False) -> Log:
    """A JSONL, parquet or CSV log, one query per line or row, in arrival order."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path}: no such file")
    if path.suffix in (".parquet", ".csv"):
        import pandas as pd

        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if "scores" not in df.columns:
            raise ValueError(f"{path}: needs a `scores` column, has {list(df.columns)}")
        scores = df["scores"]
        if path.suffix == ".csv":
            scores = scores.map(json.loads)
        ids = df["query_id"] if "query_id" in df.columns else None
        times = df["time"].astype(str) if "time" in df.columns else None
        return make_log(list(scores), ids, times, distances, str(path))

    ids, scores, times = [], [], []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: not valid JSON ({e.msg})") from None
            if not isinstance(row, dict) or "scores" not in row:
                raise ValueError(f"{path}:{n}: each line needs a `scores` list")
            ids.append(row.get("query_id", str(len(ids))))
            scores.append(row["scores"])
            times.append(row.get("time"))
    return make_log(scores, ids, times, distances, str(path))


def as_log(x, source: str = "scores") -> Log:
    """A Log as is; anything else is read as per-query score lists by make_log."""
    return x if isinstance(x, Log) else make_log(x, source=source)


def _check(name: str) -> FeatureDrift:
    if name not in available_checks():
        raise ValueError(f"unknown check {name!r}; available: {', '.join(available_checks())}")
    return REGISTRY[name]()


@dataclass
class WindowResult:
    start: int  # first query, 0-based, in the checked log
    end: int  # one past the last
    first_time: str | None
    last_time: str | None
    scores: dict[str, float]
    alarms: dict[str, bool]
    top1_change: float  # window mean top-1 minus reference mean top-1
    top1_noise: float = 0.0  # how far that moves on clean windows

    @property
    def alarm(self) -> bool:
        return any(self.alarms.values())

    def reading(self) -> str:
        return interpret(self.alarms, self.top1_change, self.top1_noise)

    def to_dict(self) -> dict:
        return {
            "start": self.start, "end": self.end, "first_time": self.first_time, "last_time": self.last_time,
            "alarm": self.alarm, "scores": self.scores, "alarms": self.alarms,
            "top1_change": self.top1_change, "reading": self.reading(),
        }


def interpret(alarms: dict[str, bool], top1_change: float, top1_noise: float = 0.0) -> str:
    """What the benchmark saw behind this pattern. Causes, not a diagnosis.

    `top1_noise` is how far the window mean top-1 moves on clean windows (the
    1 - false_alarm quantile of |change| on the calibration windows): a move within it
    counts as no move."""
    if not any(alarms.values()):
        return "No alarm."
    if alarms.get("qpp_max", False) or top1_change < -top1_noise:
        return ("Top scores fell. In the benchmark this came from a partial embedding-model upgrade "
                "(part of the index re-embedded with another model) or a chunking change. A shift in what "
                "users ask, or an intended switch to a model whose scores sit lower, does it too.")
    if top1_change > top1_noise:
        return ("Scores rose. In the benchmark the large rises came from documents indexed without "
                "normalization, which outrank everything else. An intended switch to a model whose scores "
                "sit higher does it too, harmlessly. qpp_max can't see either: it only alarms when scores fall.")
    return ("The score distribution changed. In the benchmark this came from model changes, "
            "including an intended full switch, which is harmless, and from shifts in what users ask.")


class Monitor:
    """Fitted checks plus their thresholds. Build with Monitor.fit or Monitor.load."""

    def __init__(self, reference: np.ndarray, thresholds: dict[str, float], window: int,
                 false_alarm: float, meta: dict | None = None, top1_noise: float = 0.0):
        self.reference_scores = np.asarray(reference, dtype=float)
        self.thresholds = dict(thresholds)
        self.window = window
        self.false_alarm = false_alarm
        self.meta = meta or {}
        self.top1_noise = float(top1_noise)
        ref = make_log(self.reference_scores, source="reference")
        self.reference_top1 = float(ref.scores[:, 0].mean())
        self.checks = {}
        for name in self.thresholds:
            det = _check(name)
            det.fit(ref.observation(range(len(ref))))
            self.checks[name] = det

    @classmethod
    def fit(cls, log, checks=DEFAULT_CHECKS, window: int = WINDOW, false_alarm: float = FALSE_ALARM,
            calibration_windows: int = CALIBRATION_WINDOWS, seed: int = 0) -> "Monitor":
        """Fit on a known-good log: a Log, or per-query top-k score lists (high to low)."""
        log = as_log(log, "baseline")
        if isinstance(window, bool) or not isinstance(window, int) or window < 10:
            raise ValueError(f"window has to be an integer >= 10, got {window!r}")
        if not 0 < false_alarm < 0.5:
            raise ValueError(f"false_alarm has to be in (0, 0.5), got {false_alarm}")
        checks = list(dict.fromkeys(checks))
        if not checks:
            raise ValueError("pick at least one check")
        for name in checks:
            _check(name)
        if len(log) < 2 * window:
            raise ValueError(f"the baseline has {len(log)} queries; it needs at least {2 * window} "
                             f"(two windows of {window}), and ideally {2 * MIN_QUERIES_PER_HALF // WINDOW * window} or more")
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(log))
        half = len(log) // 2
        ref_idx, pool = order[:half], order[half:]
        reference = log.scores[ref_idx]
        fitted = {name: _check(name) for name in checks}
        for det in fitted.values():
            det.fit(log.observation(ref_idx))
        windows = [rng.choice(pool, window, replace=False) for _ in range(calibration_windows)]
        ref_top1 = log.scores[ref_idx, 0].mean()
        shifts = np.array([abs(log.scores[w, 0].mean() - ref_top1) for w in windows])
        thresholds, spread = {}, {}
        for name, det in fitted.items():
            s = np.array([det.score(log.observation(w)) for w in windows])
            thresholds[name] = float(np.quantile(s, 1 - false_alarm))
            spread[name] = {"median": float(np.median(s)), "max": float(s.max())}
        meta = {
            "baseline_queries": len(log), "reference_queries": half, "calibration_queries": len(pool),
            "calibration_windows": calibration_windows, "seed": seed, "clean_scores": spread,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return cls(reference, thresholds, window, false_alarm, meta, float(np.quantile(shifts, 1 - false_alarm)))

    def warnings(self) -> list[str]:
        out = []
        per_half = self.meta.get("calibration_queries")
        if per_half is not None and per_half < MIN_QUERIES_PER_HALF * self.window // WINDOW:
            out.append(f"only {per_half} queries set the thresholds, so the calibration windows overlap a "
                       f"lot and the real false-alarm rate can be well above {self.false_alarm:.0%}. "
                       f"A baseline of {2 * MIN_QUERIES_PER_HALF * self.window // WINDOW}+ queries is safer.")
        return out

    def check(self, log) -> list[WindowResult]:
        """Cut a log (a Log, or per-query score lists in arrival order) into consecutive windows
        of `window` queries and score each. Queries that don't fill a last window are skipped."""
        log = as_log(log, "log")
        if len(log) < self.window:
            raise ValueError(f"the log has {len(log)} queries, fewer than one window of {self.window}")
        results = []
        for start in range(0, len(log) - self.window + 1, self.window):
            idx = np.arange(start, start + self.window)
            obs = log.observation(idx)
            scores = {name: float(det.score(obs)) for name, det in self.checks.items()}
            results.append(WindowResult(
                start=start, end=start + self.window,
                first_time=log.times[start], last_time=log.times[start + self.window - 1],
                scores=scores,
                alarms={name: scores[name] > self.thresholds[name] for name in scores},
                top1_change=float(log.scores[idx, 0].mean() - self.reference_top1),
                top1_noise=self.top1_noise,
            ))
        return results

    def check_window(self, scores, times=None) -> WindowResult:
        """Score one window: exactly `window` queries' top-k scores, for calling from a service
        that collects its own windows."""
        log = make_log(scores, times=times, source="window")
        if len(log) != self.window:
            raise ValueError(f"a window has {self.window} queries (the baseline's setting), got {len(log)}")
        return self.check(log)[0]

    @property
    def burned_in(self) -> bool:
        return "burn_in" in self.meta

    def burn_in(self, log, windows: int = BURN_IN_WINDOWS) -> list[str]:
        """Re-centre each threshold on the first `windows` windows of `log`, which must be clean.

        Warns when most burn-in windows alarm on a check's fit threshold, the sign that the
        burn-in itself was not clean.

        new threshold = median of the check on those windows + (fit threshold - median of the
        check on the fit's calibration windows). Running it again starts from the fit thresholds,
        not from the last burn-in. Returns warnings; the monitor is changed in place."""
        log = as_log(log, "burn-in log")
        if isinstance(windows, bool) or not isinstance(windows, int) or windows < MIN_BURN_IN_WINDOWS:
            raise ValueError(f"windows has to be an integer >= {MIN_BURN_IN_WINDOWS}, got {windows!r}")
        clean = self.meta.get("clean_scores")
        if not clean or any(name not in clean for name in self.thresholds):
            raise ValueError("this baseline has no calibration medians (it predates burn-in); refit it")
        have = len(log) // self.window
        if have < windows:
            raise ValueError(f"the burn-in log has {len(log)} queries, {have} windows of {self.window}; "
                             f"it needs {windows} ({windows * self.window} queries)")
        fit_thresholds = self.meta.get("burn_in", {}).get("fit_thresholds", self.thresholds)
        results = self.check(Log(log.query_ids[:windows * self.window], log.scores[:windows * self.window],
                                 log.times[:windows * self.window]))
        warnings = []
        # A few burn-in windows above a 5% threshold is normal (3 checks x 10 windows). The level is
        # suspect when most of them are: then the median sits above the fit threshold, and re-centring
        # on it would hide whatever raised it.
        shifted = {}
        for name, t in fit_thresholds.items():
            above = sum(r.scores[name] > t for r in results)
            if np.median([r.scores[name] for r in results]) > t:
                shifted[name] = above
        if shifted:
            which = ", ".join(f"{n} ({k} of {windows} windows)" for n, k in shifted.items())
            warnings.append(f"most burn-in windows already alarm on the fit thresholds: {which}. If something was "
                            "wrong during the burn-in, the shifted thresholds will hide it; confirm these queries "
                            "are healthy before trusting the result.")
        new = {}
        for name, t in fit_thresholds.items():
            level = float(np.median([r.scores[name] for r in results]))
            new[name] = level + (t - clean[name]["median"])
        self.thresholds = new
        self.meta["burn_in"] = {
            "windows": windows, "queries": windows * self.window, "fit_thresholds": dict(fit_thresholds),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return warnings

    def to_dict(self) -> dict:
        from importlib.metadata import PackageNotFoundError, version

        try:
            v = version("silent-rag")
        except PackageNotFoundError:
            v = None
        return {
            "format": FORMAT, "version": v, "window": self.window, "false_alarm": self.false_alarm,
            "thresholds": self.thresholds, "top1_noise": self.top1_noise, "meta": self.meta,
            "reference_scores": np.round(self.reference_scores, 6).tolist(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "Monitor":
        try:
            d = json.loads(Path(path).read_text())
        except FileNotFoundError:
            raise ValueError(f"{path}: no such file") from None
        except json.JSONDecodeError:
            raise ValueError(f"{path}: not a baseline file (invalid JSON)") from None
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} baseline")
        return cls(np.array(d["reference_scores"]), d["thresholds"], d["window"], d["false_alarm"], d.get("meta"),
                   d.get("top1_noise", 0.0))


def format_report(monitor: Monitor, results: list[WindowResult], leftover: int) -> str:
    names = list(monitor.thresholds)
    lines = [f"{len(results)} windows of {monitor.window} queries, "
             f"thresholds set for {monitor.false_alarm:.0%} false alarms on the baseline.", ""]
    head = ["window", "queries"] + names + ["top-1 change", "alarm"]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for i, r in enumerate(results, 1):
        when = f"{r.start + 1}-{r.end}"
        if r.first_time:
            when += f" ({r.first_time} to {r.last_time})"
        cells = [f"{r.scores[n]:.3f}{' *' if r.alarms[n] else ''}" for n in names]
        lines.append("| " + " | ".join([str(i), when, *cells, f"{r.top1_change:+.3f}",
                                         "ALARM" if r.alarm else "-"]) + " |")
    lines.append("")
    lines.append("* = above threshold (" + ", ".join(f"{n} {monitor.thresholds[n]:.3f}" for n in names) + ")")
    if leftover:
        lines.append(f"The last {leftover} queries don't fill a window and weren't checked.")
    readings = {}
    for i, r in enumerate(results, 1):
        if r.alarm:
            readings.setdefault(r.reading(), []).append(i)
    for text, idx in readings.items():
        label = "Window" if len(idx) == 1 else "Windows"
        lines += ["", f"{label} {', '.join(map(str, idx))}: {text}"]
    if readings:
        lines += ["", "An alarm means the scores look different from the baseline, not that answers got worse. "
                      "Check a sample of these queries by hand, or run a quality check, before acting."]
    return "\n".join(lines)


CHECK_LABELS = {
    "qpp_max": "Top-1 score fell (qpp_max)",
    "ks_top1": "KS test on top-1 scores (ks_top1)",
    "psi_mean10": "PSI on mean top-10 score (psi_mean10)",
}


def _esc(x) -> str:
    import html as _html

    return _html.escape(str(x), quote=True)


def _bars(values, threshold, alarms, labels, height=120, width=760) -> str:
    """An inline SVG bar chart: one bar per window, the threshold as a dashed line."""
    n = len(values)
    hi = max(max(values), threshold)
    # a one-sided check (qpp_*) can go far below zero when scores rise; clip that side so the
    # bars near the threshold stay readable. Clipped bars are drawn faded.
    lo = max(min(0.0, min(values), threshold), -1.5 * hi if hi > 0 else float("-inf"))
    span = (hi - lo) or 1.0
    pad_top, pad_bottom = 8, 4
    usable = height - pad_top - pad_bottom

    def y(v):
        return pad_top + (hi - max(v, lo)) / span * usable

    step = width / n
    bar = max(1.0, step - (2 if step > 6 else 0.5))
    parts = [f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" role="img" '
             f'aria-label="one bar per window; dashed line is the threshold">']
    zero = y(0.0)
    for i, (v, a, lab) in enumerate(zip(values, alarms, labels)):
        top, bottom = sorted((y(v), zero))
        cls = ("bar alarm" if a else "bar") + (" clipped" if v < lo else "")
        parts.append(f'<rect class="{cls}" x="{i * step:.2f}" y="{top:.2f}" width="{bar:.2f}" '
                     f'height="{max(bottom - top, 1):.2f}" rx="1.5"><title>{_esc(lab)}: {v:.4f}'
                     f'{" (alarm)" if a else ""}</title></rect>')
    parts.append(f'<line class="threshold" x1="0" x2="{width}" y1="{y(threshold):.2f}" y2="{y(threshold):.2f}"/>')
    if lo < 0 < hi:
        parts.append(f'<line class="zero" x1="0" x2="{width}" y1="{zero:.2f}" y2="{zero:.2f}"/>')
    parts.append("</svg>")
    return "".join(parts)


def html_report(monitor: Monitor, results: list[WindowResult], leftover: int, source: str | None = None) -> str:
    """A self-contained HTML page (no scripts, no external files) of a check run."""
    names = list(monitor.thresholds)
    n_alarm = sum(r.alarm for r in results)
    labels = []
    for i, r in enumerate(results, 1):
        lab = f"window {i}, queries {r.start + 1}-{r.end}"
        if r.first_time:
            lab += f", {r.first_time} to {r.last_time}"
        labels.append(lab)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = monitor.meta
    calib = "re-centred on " + f"{meta['burn_in']['windows']} burn-in windows" if monitor.burned_in else "fit thresholds"

    charts = []
    for n in names:
        vals = [r.scores[n] for r in results]
        al = [r.alarms[n] for r in results]
        charts.append(
            f'<section class="chart"><div class="chart__head"><h3>{_esc(CHECK_LABELS.get(n, n))}</h3>'
            f'<span class="muted">{sum(al)} of {len(al)} windows above {monitor.thresholds[n]:.4f}</span></div>'
            f'{_bars(vals, monitor.thresholds[n], al, labels)}</section>')
    readings = {}
    for i, r in enumerate(results, 1):
        if r.alarm:
            readings.setdefault(r.reading(), []).append(i)
    read_html = "".join(
        f'<li><b>{"Window" if len(ix) == 1 else "Windows"} {", ".join(map(str, ix))}.</b> {_esc(t)}</li>'
        for t, ix in readings.items())

    head = "".join(f"<th>{_esc(n)}</th>" for n in names)
    rows = []
    for i, r in enumerate(results, 1):
        when = f"{r.start + 1}–{r.end}"
        t = f'<span class="muted small">{_esc(r.first_time)} to {_esc(r.last_time)}</span>' if r.first_time else ""
        cells = "".join(f'<td class="num{" hot" if r.alarms[n] else ""}">{r.scores[n]:.4f}</td>' for n in names)
        rows.append(f'<tr class="{"is-alarm" if r.alarm else ""}"><td class="num">{i}</td><td>{when} {t}</td>{cells}'
                    f'<td class="num">{r.top1_change:+.4f}</td><td>{"ALARM" if r.alarm else "–"}</td></tr>')
    thr = "".join(f"<td class='num'>{monitor.thresholds[n]:.4f}</td>" for n in names)

    status = (f'<p class="status bad">{n_alarm} of {len(results)} windows alarmed</p>' if n_alarm
              else f'<p class="status good">No alarms in {len(results)} windows</p>')
    left = f"<p class='muted'>The last {leftover} queries don't fill a window and weren't checked.</p>" if leftover else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>silent-rag report{(" – " + _esc(source)) if source else ""}</title>
<style>
:root {{ --bg:#f7f6f2; --ink:#16181d; --muted:#6b6f78; --line:#dedbd2; --blue:#2f5bd3; --red:#c2402f; --green:#2f7d4f; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; }}
main {{ max-width:860px; margin:0 auto; padding:48px 24px 80px; }}
h1 {{ font-size:26px; font-weight:600; margin:0 0 4px; letter-spacing:-0.01em; }}
h2 {{ font-size:17px; font-weight:600; margin:40px 0 12px; }}
h3 {{ font-size:14px; font-weight:600; margin:0; }}
.muted {{ color:var(--muted); }} .small {{ font-size:12px; }}
.status {{ font-size:20px; font-weight:600; margin:28px 0 4px; }} .status.bad {{ color:var(--red); }} .status.good {{ color:var(--green); }}
dl {{ display:grid; grid-template-columns:max-content 1fr; gap:4px 20px; margin:16px 0 0; font-size:14px; }}
dt {{ color:var(--muted); }} dd {{ margin:0; }}
.chart {{ margin:0 0 22px; }} .chart__head {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin-bottom:6px; flex-wrap:wrap; }}
.chart__head span {{ font-size:12px; }}
svg {{ display:block; width:100%; height:120px; background:#fff; border:1px solid var(--line); border-radius:6px; }}
.bar {{ fill:#b9c0cc; }} .bar.alarm {{ fill:var(--red); }} .bar.clipped {{ opacity:.45; }}
.threshold {{ stroke:var(--blue); stroke-width:1.5; stroke-dasharray:5 4; vector-effect:non-scaling-stroke; }}
.zero {{ stroke:#999; stroke-width:1; vector-effect:non-scaling-stroke; }}
ul.readings {{ padding-left:18px; }} ul.readings li {{ margin-bottom:8px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th, td {{ text-align:left; padding:6px 10px 6px 0; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ font-weight:600; color:var(--muted); }}
td.num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }} td.hot {{ color:var(--red); font-weight:600; }}
tr.is-alarm td:last-child {{ color:var(--red); font-weight:600; }}
.note {{ margin-top:28px; font-size:13px; color:var(--muted); }}
</style></head><body><main>
<h1>Retrieval score monitor</h1>
<p class="muted">silent-rag report{(" for " + _esc(source)) if source else ""}, {created}</p>
{status}
<dl>
<dt>Windows</dt><dd>{len(results)} of {monitor.window} queries</dd>
<dt>Thresholds</dt><dd>{monitor.false_alarm:.0%} false alarms on the baseline, {calib}</dd>
<dt>Baseline</dt><dd>{meta.get("baseline_queries", "?")} queries, fit {_esc(meta.get("created", "?"))}</dd>
</dl>
<h2>Each check, window by window</h2>
<p class="muted small">Bars are window scores, red when above the dashed threshold. Hover a bar for its window.</p>
{"".join(charts)}
{"<h2>What the benchmark saw behind these patterns</h2><ul class='readings'>" + read_html + "</ul>" if readings else ""}
<h2>All windows</h2>
<table><thead><tr><th>#</th><th>Queries</th>{head}<th>Top-1 change</th><th>Alarm</th></tr></thead>
<tbody>{"".join(rows)}<tr><td></td><td class="muted">threshold</td>{thr}<td></td><td></td></tr></tbody></table>
{left}
<p class="note">An alarm means the scores look different from the baseline, not that answers got worse. Check a sample of the
alarmed queries by hand, or run a relevance check, before acting. Thresholds hold for the model, index, k and window size the
baseline was fit on.</p>
</main></body></html>
"""


def cmd_fit(args) -> int:
    log = read_log(args.log, args.distances)
    checks = [c.strip() for c in args.checks.split(",")] if args.checks else DEFAULT_CHECKS
    m = Monitor.fit(log, checks, args.window, args.false_alarm, args.calibration_windows, args.seed)
    m.save(args.out)
    print(f"fit {len(m.thresholds)} checks on {len(log)} queries; thresholds for "
          f"{m.false_alarm:.0%} false alarms on windows of {m.window}:")
    for name, t in m.thresholds.items():
        print(f"  {name:<12} {t:.4f}")
    for w in m.warnings():
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {args.out}")
    return 0


def cmd_burnin(args) -> int:
    m = Monitor.load(args.baseline)
    log = read_log(args.log, args.distances)
    before = dict(m.meta.get("burn_in", {}).get("fit_thresholds", m.thresholds))
    for w in m.burn_in(log, args.windows):
        print(f"warning: {w}", file=sys.stderr)
    out = args.out or args.baseline
    m.save(out)
    print(f"re-centred {len(m.thresholds)} thresholds on the first {args.windows} windows "
          f"({args.windows * m.window} queries) of {args.log}:")
    for name, t in m.thresholds.items():
        print(f"  {name:<12} {before[name]:.4f} -> {t:.4f}")
    print(f"wrote {out}")
    return 0


def cmd_check(args) -> int:
    m = Monitor.load(args.baseline)
    log = read_log(args.log, args.distances)
    results = m.check(log)
    leftover = len(log) - (results[-1].end if results else 0)
    if args.html:
        Path(args.html).write_text(html_report(m, results, leftover, Path(args.log).name))
        print(f"wrote {args.html}", file=sys.stderr)
    if args.json:
        print(json.dumps({"windows": [r.to_dict() for r in results], "thresholds": m.thresholds,
                          "leftover_queries": leftover}, indent=2))
    else:
        print(format_report(m, results, leftover))
    return 1 if any(r.alarm for r in results) else 0


def cmd_judge(args) -> int:
    from silent_rag import judge as J

    m = Monitor.load(args.baseline)
    log = read_log(args.log, args.distances)
    results = m.check(log)
    picked = [(i, r) for i, r in enumerate(results, 1) if args.all or r.alarm]
    if not picked:
        print(f"No alarms in {len(results)} windows, so nothing to judge (--all judges every window).")
        return 0
    J.check_model(args.model)
    texts, ref = J.read_texts(args.log, args.depth), J.read_texts(args.reference, args.depth)
    if len(texts.queries) != len(log):
        raise ValueError(f"{args.log}: {len(texts.queries)} lines with text for {len(log)} queries")
    system = J.system_prompt(args.domain)
    ref_idx = J.sample(len(ref.queries), args.queries, args.seed)
    win_idx = {i: r.start + J.sample(r.end - r.start, args.queries, args.seed + i) for i, r in picked}
    pairs = [(ref.queries[q], d) for q in ref_idx for d in ref.docs[q]]
    pairs += [(texts.queries[q], d) for idx in win_idx.values() for q in idx for d in texts.docs[q]]
    cache = J.Cache(args.cache)
    keys = [J.key(args.model, system, q, d) for q, d in pairs]
    have = cache.get(keys)
    todo = list({k: p for k, p in zip(keys, pairs) if k not in have}.values())
    est = J.estimate(todo, args.model, system)
    print(f"{len(picked)} window(s) to judge with {args.model}: {len(pairs)} query-document pairs, "
          f"{len(pairs) - len(todo)} cached, {len(todo)} to judge, estimated ${est:.2f}", file=sys.stderr)
    if args.estimate:
        return 0
    if args.max_usd is not None and est > args.max_usd:
        raise ValueError(f"estimated ${est:.2f} is over --max-usd {args.max_usd:.2f}; judge fewer --queries or raise it")
    got = J.run(pairs, args.model, system, cache,
                progress=lambda n, t: print(f"judged {n}/{t}", file=sys.stderr, flush=True))
    spent = sum(got[k].cost_usd for k in {J.key(args.model, system, q, d) for q, d in todo})
    ref_share = J.irrelevant_shares(ref, ref_idx, args.depth, got, args.model, system)
    verdicts = []
    for i, idx in win_idx.items():
        share = J.irrelevant_shares(texts, idx, args.depth, got, args.model, system)
        p, ok = J.compare(share, ref_share, args.min_diff)
        verdicts.append(J.Verdict(i, float(share.mean()) if len(share) else float("nan"),
                                  float(ref_share.mean()), p, ok))
    if args.json:
        print(json.dumps({"reference_irrelevant": float(ref_share.mean()), "spent_usd": round(spent, 4),
                          "windows": [v.__dict__ for v in verdicts]}, indent=2))
    else:
        print(f"Known-good queries: {ref_share.mean():.1%} of the top {args.depth} judged irrelevant "
              f"({len(ref_share)} queries).\n")
        print("| window | irrelevant | vs known-good | p | verdict |")
        print("|---|---|---|---|---|")
        for v in verdicts:
            print(f"| {v.window} | {v.irrelevant:.1%} | {v.irrelevant - v.reference:+.1%} | {v.p_value:.3f} | "
                  f"{'WORSE' if v.confirmed else 'not worse'} |")
        n_worse = sum(v.confirmed for v in verdicts)
        if n_worse:
            print(f"\nWORSE: the judge found these results worse than known-good by at least {args.min_diff:.0%} "
                  f"(p < {J.ALPHA}).", end=" ")
        else:
            print("\nNo window is clearly worse than known-good: the alarms look like change, not damage.", end=" ")
        print(f"Spent ${spent:.2f}.")
    return 1 if any(v.confirmed for v in verdicts) else 0


def main(argv=None) -> int:
    from silent_rag import __version__

    p = argparse.ArgumentParser(prog="silent-rag", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"silent-rag {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="set thresholds from a known-good log")
    f.add_argument("--log", required=True, help="JSONL, parquet or CSV, one query per line")
    f.add_argument("--out", required=True, help="where to write the baseline (JSON)")
    f.add_argument("--checks", help=f"comma-separated, default {','.join(DEFAULT_CHECKS)}")
    f.add_argument("--window", type=int, default=WINDOW, help=f"queries per window, default {WINDOW}")
    f.add_argument("--false-alarm", type=float, default=FALSE_ALARM, help="default 0.05")
    f.add_argument("--calibration-windows", type=int, default=CALIBRATION_WINDOWS)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--distances", action="store_true", help="scores are distances (lower = closer)")

    c = sub.add_parser("check", help="check a new log against a baseline; exits 1 if anything alarms")
    c.add_argument("--log", required=True)
    c.add_argument("--baseline", required=True)
    c.add_argument("--json", action="store_true", help="machine-readable output")
    c.add_argument("--html", help="also write a self-contained HTML report to this path")
    c.add_argument("--distances", action="store_true")

    b = sub.add_parser("burnin", help="re-centre a baseline's thresholds on the first clean windows of live traffic")
    b.add_argument("--log", required=True, help="the first queries after a verified-healthy deploy")
    b.add_argument("--baseline", required=True)
    b.add_argument("--out", help="where to write the updated baseline (default: overwrite --baseline)")
    b.add_argument("--windows", type=int, default=BURN_IN_WINDOWS, help=f"default {BURN_IN_WINDOWS}")
    b.add_argument("--distances", action="store_true")

    j = sub.add_parser("judge", help="have an LLM confirm or dismiss alarms; exits 1 if any window got worse")
    j.add_argument("--log", required=True, help="the checked log, with `query` and `docs` text on each line")
    j.add_argument("--baseline", required=True)
    j.add_argument("--reference", required=True, help="a known-good log with text (e.g. the one you fit on)")
    j.add_argument("--model", default="claude-haiku-5-5", help="claude-haiku-5-5 (default), claude-sonnet-5-5, "
                   "claude-opus-5-5, or ollama:<name> for a local model")
    j.add_argument("--domain", help="what the documents are, e.g. 'medical research abstracts'")
    j.add_argument("--queries", type=int, default=100, help="queries judged per window, default 100")
    j.add_argument("--depth", type=int, default=5, help="top documents judged per query, default 5")
    j.add_argument("--min-diff", type=float, default=0.05, help="how much worse counts, default 0.05")
    j.add_argument("--all", action="store_true", help="judge every window, not only the alarmed ones")
    j.add_argument("--estimate", action="store_true", help="print the cost estimate and stop")
    j.add_argument("--max-usd", type=float, help="refuse to start if the estimate is above this")
    j.add_argument("--cache", help="judgement cache (default ~/.cache/silent-rag/judgements.sqlite)")
    j.add_argument("--json", action="store_true")
    j.add_argument("--seed", type=int, default=0)
    j.add_argument("--distances", action="store_true")

    d = sub.add_parser("demo", help="real NFCorpus logs with failures injected on purpose (bundled, no download)")
    d.add_argument("--out", help="also write the demo's logs and baseline to this folder")

    sub.add_parser("checks", help="list the checks you can pick")
    sub.add_parser("mcp", help="run as an MCP server over stdio (needs silent-rag[mcp])")

    args = p.parse_args(argv)
    try:
        if args.cmd == "fit":
            return cmd_fit(args)
        if args.cmd == "check":
            return cmd_check(args)
        if args.cmd == "burnin":
            return cmd_burnin(args)
        if args.cmd == "judge":
            return cmd_judge(args)
        if args.cmd == "checks":
            print("\n".join(available_checks()))
            return 0
        if args.cmd == "mcp":
            from silent_rag.mcp_server import main as serve

            serve()
            return 0
        from silent_rag.demo import demo

        return demo(Path(args.out) if args.out else None)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
