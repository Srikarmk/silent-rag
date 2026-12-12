<!-- mcp-name: io.github.Srikarmk/silent-rag -->
# silent-rag

[![PyPI](https://img.shields.io/pypi/v/silent-rag)](https://pypi.org/project/silent-rag/)
[![CI](https://github.com/Srikarmk/silent-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikarmk/silent-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

When a RAG system's retrieval breaks, nothing crashes. An embedding upgrade dies halfway, a
second ingest pipeline skips normalization, and the assistant keeps writing fluent answers from
the wrong documents while every dashboard stays green.

silent-rag notices. It reads the top-10 similarity scores your vector search already returns,
learns what a healthy week looks like, and tells you when today stops looking like that week.
It needs no relevance labels, no model and no API key.

```bash
pipx install silent-rag
silent-rag demo
```

The demo runs on real retrieval logs (NFCorpus, with failures injected on purpose) and prints
the monitor's verdict next to the damage the benchmark measured, which the monitor never sees.

**Site and in-browser checker:** [srikarmk.github.io/silent-rag](https://srikarmk.github.io/silent-rag/)

## Use it on your own logs

Log one line per query with the scores of its top 10 results, high to low:

```json
{"query_id": "q1", "scores": [0.71, 0.69, 0.66, 0.64, 0.61, 0.60, 0.58, 0.57, 0.55, 0.54]}
```

An optional `time` field labels windows. Parquet and CSV with the same columns work too, and
`--distances` flips stores that return distances (lower = closer).

```bash
# 1. a week you trust: sets each alarm line so 5% of healthy windows cross it
silent-rag fit --log last_week.jsonl --out baseline.json

# 2. optional, after deploying somewhere new: re-centre on its first clean windows
silent-rag burnin --log first_hours.jsonl --baseline baseline.json

# 3. every day, hour or deploy: exits 1 on an alarm, so cron or CI can act on it
silent-rag check --log today.jsonl --baseline baseline.json --html report.html
```

`check` cuts the log into windows of 100 queries, runs three checks on each, and says in plain
words what that pattern of alarms meant in the benchmark. The HTML report is one self-contained
file.

From Python:

```python
from silent_rag import Monitor

m = Monitor.fit(good_week_scores)        # per-query top-10 score lists
for w in m.check(today_scores):
    print(w.alarm, w.reading())
```

## What it catches, and how we know

The three checks are the ones that held up in the
[Silent-RAG-Failures](https://github.com/Srikarmk/Silent-RAG-Failures) benchmark, where every
threshold was chosen on one dataset (NFCorpus), the code was frozen, and the results come from
six datasets it never saw: SciFact, FiQA, ArguAna, SciDocs and two CQADupStack forums.

| Check | Asks | Held-out result |
|---|---|---|
| `qpp_max` | Did the average top score fall? | Caught a half-finished embedding upgrade with AUROC 0.91 to 0.96 on all six datasets, for 0.3 ms a window |
| `ks_top1` | Did the distribution of top scores change, either way? | With PSI, caught every harmful window of documents indexed without normalization, where scores *rise* and `qpp_max` is blind |
| `psi_mean10` | Did the mean top-10 scores move into different ranges? | As above |

What it can't do, and what to do about it:

- **An alarm means change, not damage.** A finished, intended model upgrade trips the drift
  checks too, and on four of six datasets that upgrade made search better. Treat an alarm as
  the reason to look, then confirm with `silent-rag judge` or a person.
- **Thresholds are local.** A 5% false-alarm target fit on one corpus landed at 7% to 32% on
  others. Fit on your own traffic (1,000+ queries is best), run `burnin` after deploying
  somewhere new, and refit after any intended change to the model, index, k or window size.
- **Some damage barely moves these scores.** Off-topic documents did no measurable harm in the
  benchmark, but stale copies of updated documents did (0.098 nDCG@10 on NFCorpus), and
  `qpp_max` scored only 0.63 AUROC on them. The score-gap check did better (`--checks qpp_gap,...`,
  AUROC 0.92). Check what goes into the index and delete old versions.

## Confirm an alarm with an LLM judge

```bash
pip install 'silent-rag[judge]'
silent-rag judge --log today.jsonl --baseline baseline.json --reference last_week.jsonl --estimate
silent-rag judge --log today.jsonl --baseline baseline.json --reference last_week.jsonl --max-usd 1
```

For each alarmed window the judge asks a model whether each query's top 5 documents are
relevant, and compares the irrelevant share with the same judge on known-good queries. It says
WORSE only when the window is clearly worse (one-sided Welch t-test, p < 0.05, and at least 5
points). The log lines it reads also carry `query` and `docs` (the top documents' text, in rank
order).

The default model is `claude-haiku-5-5` (sign in with `ant auth login`, or set
`ANTHROPIC_API_KEY`); `--model ollama:<name>` runs a local model for free and keeps every
document on your machine. Judgements are cached, so a rerun never pays twice, and `--estimate`
prices a run before it starts.

In the benchmark this two-stage setup caught 54.1% of harmful windows instead of 39.0% and cut
false alarms from 13.3% to 5.2%. That was on NFCorpus only, with a local Qwen3 judge and a
prompt written for medical abstracts. The prompt here is general (`--domain` tells it what the
documents are), so treat its verdict as a second opinion.

## In GitHub Actions

```yaml
- uses: Srikarmk/silent-rag@v1
  with:
    log: logs/retrieval-today.jsonl
    baseline: monitoring/baseline.json
```

The step fails on an alarm (set `fail-on-alarm: false` to only report), uploads the HTML report
as an artifact, writes a summary to the job page, and sets an `alarm` output. Run it on a
schedule against yesterday's logs, or after every deploy that touches the index.

## As an MCP server

```bash
claude mcp add silent-rag -- uvx --from 'silent-rag[mcp]' silent-rag mcp
```

An agent gets five tools: `fit_baseline`, `check_log`, `check_scores`, `burn_in` and `demo`.
They read logs and baselines from paths, write only the baseline files they're asked to, and
never call a model or the network. The paid judge stays on the command line.

## The research behind it

silent-rag is the product half of Silent-RAG-Failures, a Northeastern DS5500 capstone (Fall
2026) by Kameswara Sai Srikar Manda, Alekhya Bulusu, Shane Hussey and Ying-Jen Chiang. The
benchmark injects four kinds of ordinary maintenance failure at 10% to 90% of an index, pairs
each with a harmless change that looks similar, and grades 16 label-free checks against
measured nDCG@10 damage. Its code, results and monitoring guide are at
[github.com/Srikarmk/Silent-RAG-Failures](https://github.com/Srikarmk/Silent-RAG-Failures).
silent-rag 0.2 to 0.3.1 were published from that repository; 1.0 moved here.

## License

MIT. See [LICENSE](LICENSE) and [CHANGELOG.md](CHANGELOG.md).
