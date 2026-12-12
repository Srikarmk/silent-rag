"""MCP server (stdio): the monitor as tools an agent can call on a team's retrieval logs.

It reads logs and baselines from paths the agent gives it and writes only the baseline files
it is asked to write. It never calls a model or the network; the paid `judge` step is left
to the CLI, where the cost estimate and --max-usd guard are in front of the person paying.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from silent_rag import __version__
from silent_rag import monitor as mon

INSTRUCTIONS = (
    "silent-rag watches the top-10 similarity scores a RAG system's retriever returns and says when they stop "
    "looking like a known-good period. Workflow: fit_baseline on a log from a period the user trusts, then "
    "check_log on newer logs. A log is JSON Lines with one query per line, {\"query_id\": ..., \"scores\": "
    "[top-10 similarities, high to low]}; parquet and CSV with the same columns work too. An alarm means the "
    "scores changed, not that answers got worse: an intended model upgrade trips it as well, so report the "
    "'reading' and suggest a quality check before anyone acts. Thresholds hold only for the model, index, k and "
    "window size they were fit on."
)

mcp = MCPServer("silent-rag", instructions=INSTRUCTIONS, version=__version__)
READS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

LogPath = Annotated[str, Field(description="Path to a log: JSONL (one {query_id, scores} object per line), "
                                           "parquet or CSV, queries in arrival order.", min_length=1)]
BaselinePath = Annotated[str, Field(description="Path to a baseline JSON made by fit_baseline.", min_length=1)]
Distances = Annotated[bool, Field(description="True if the scores are distances (lower = closer).")]


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise ToolError(str(e)) from None


def _report(m: mon.Monitor, results: list[mon.WindowResult], leftover: int) -> dict[str, Any]:
    return {
        "windows": [r.to_dict() for r in results],
        "alarmed_windows": [i for i, r in enumerate(results, 1) if r.alarm],
        "thresholds": m.thresholds,
        "window_size": m.window,
        "leftover_queries": leftover,
        "summary": mon.format_report(m, results, leftover),
    }


@mcp.tool(title="Fit a baseline on a known-good log", annotations=WRITES)
def fit_baseline(
    log_path: LogPath,
    out_path: Annotated[str, Field(description="Where to write the baseline JSON.", min_length=1)],
    window: Annotated[int, Field(description="Queries per window.", ge=10, le=10_000)] = mon.WINDOW,
    false_alarm: Annotated[float, Field(description="Share of healthy windows allowed to alarm.", gt=0, lt=0.5)] = mon.FALSE_ALARM,
    distances: Distances = False,
) -> dict[str, Any]:
    """Use once per setup, on a log from a period the user trusts (1,000+ queries is best). Sets each check's alarm threshold so that `false_alarm` of healthy windows alarm, and writes the baseline file check_log needs."""
    log = _call(mon.read_log, log_path, distances)
    m = _call(mon.Monitor.fit, log, window=window, false_alarm=false_alarm)
    m.save(out_path)
    return {"baseline": str(Path(out_path)), "queries": len(log), "thresholds": m.thresholds,
            "warnings": m.warnings()}


@mcp.tool(title="Check a log against a baseline", annotations=READS)
def check_log(log_path: LogPath, baseline_path: BaselinePath, distances: Distances = False) -> dict[str, Any]:
    """Use to ask "has retrieval changed?" for a newer log. Cuts it into windows, runs the checks, and returns each window's scores, alarms and a plain-language reading of what such a pattern meant in the benchmark."""
    m = _call(mon.Monitor.load, baseline_path)
    log = _call(mon.read_log, log_path, distances)
    results = _call(m.check, log)
    return _report(m, results, len(log) - (results[-1].end if results else 0))


@mcp.tool(title="Check one window of scores", annotations=READS)
def check_scores(
    scores: Annotated[list[list[float]], Field(description="One list of top-k similarity scores (k >= 10, high to "
                                                           "low) per query; exactly the baseline's window size.")],
    baseline_path: BaselinePath,
) -> dict[str, Any]:
    """Use when the scores are at hand rather than in a file: checks one window of queries against a baseline."""
    m = _call(mon.Monitor.load, baseline_path)
    r = _call(m.check_window, scores)
    return {**r.to_dict(), "thresholds": m.thresholds}


@mcp.tool(title="Re-centre a baseline on a new deployment", annotations=WRITES)
def burn_in(
    log_path: Annotated[str, Field(description="The first queries after a deployment verified healthy "
                                               "(at least 10 windows).", min_length=1)],
    baseline_path: BaselinePath,
    out_path: Annotated[str | None, Field(description="Where to write the result; default overwrites the baseline.")] = None,
    distances: Distances = False,
) -> dict[str, Any]:
    """Use after deploying to a new environment whose scores sit at a slightly different level: shifts each threshold to this deployment's clean windows. The burn-in queries must be healthy."""
    m = _call(mon.Monitor.load, baseline_path)
    before = dict(m.meta.get("burn_in", {}).get("fit_thresholds", m.thresholds))
    warnings = _call(m.burn_in, _call(mon.read_log, log_path, distances))
    out = out_path or baseline_path
    m.save(out)
    return {"baseline": out, "thresholds_before": before, "thresholds_after": m.thresholds, "warnings": warnings}


@mcp.tool(title="Run the built-in demo", annotations=READS)
def demo() -> dict[str, Any]:
    """Use to show what the monitor does: real NFCorpus retrieval logs with failures injected on purpose, the monitor's verdict per window, and the nDCG@10 damage the benchmark measured (which the monitor never sees)."""
    import json

    from silent_rag.demo import data_path

    truth = json.loads(data_path("truth.json").read_text())
    m = mon.Monitor.fit(mon.read_log(data_path("baseline.jsonl")), window=truth["window"])
    results = m.check(mon.read_log(data_path("today.jsonl")))
    out = _report(m, results, 0)
    for w, t in zip(out["windows"], truth["windows"]):
        w["condition"], w["ndcg_drop"], w["harmful"] = t["condition"], t["ndcg_drop"], t["harmful"]
    return out


def main() -> None:
    mcp.run()
