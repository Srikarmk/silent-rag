"""`silent-rag demo`: the monitor on real retrieval logs, no downloads.

The bundled logs are the top-10 similarity scores of NFCorpus training queries, made by the
Silent-RAG-Failures benchmark: a known-good baseline (1,554 queries) and a "today" log of
eight windows of 100 queries, two per condition: clean, a partial embedding upgrade, 10% of
documents indexed without normalization, and a full, intended model switch (harmless). The
benchmark also measured what each condition did to nDCG@10, which the monitor never sees;
the demo prints that next to the monitor's verdict.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from silent_rag.monitor import Monitor, format_report, read_log


def data_path(name: str) -> Path:
    return Path(str(files("silent_rag") / "data" / name))


def demo(out: Path | None = None) -> int:
    baseline = read_log(data_path("baseline.jsonl"))
    today = read_log(data_path("today.jsonl"))
    truth = json.loads(data_path("truth.json").read_text())

    monitor = Monitor.fit(baseline, window=truth["window"])
    results = monitor.check(today)

    print(f"Baseline: {len(baseline)} queries from a healthy index. Today: {len(today)} queries, "
          f"{len(results)} windows of {monitor.window}.\n")
    print("## What the monitor says\n")
    print(format_report(monitor, results, 0))
    print("\n## What actually happened (nDCG@10 drop, which the monitor never sees)\n")
    print("| window | condition | nDCG@10 drop | monitor |")
    print("|---|---|---|---|")
    for i, (r, t) in enumerate(zip(results, truth["windows"]), 1):
        print(f"| {i} | {t['condition']} | {t['ndcg_drop']:+.3f} | {'ALARM' if r.alarm else '-'} |")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name in ("baseline.jsonl", "today.jsonl"):
            (out / name).write_text(data_path(name).read_text())
        monitor.save(out / "baseline.json")
        print(f"\nWrote {out}/baseline.jsonl, {out}/today.jsonl and {out}/baseline.json. Try:\n"
              f"  silent-rag check --log {out}/today.jsonl --baseline {out}/baseline.json --html report.html")
    else:
        print("\nRun `silent-rag demo --out demo` to get these files and try the commands yourself.")
    return 0
