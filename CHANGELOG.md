# Changelog

## 1.0.0 (2026-12-12)

silent-rag moves to its own repository, out of the Silent-RAG-Failures benchmark.

- `silent-rag` is the command now; `silent-rag-monitor` still works.
- `silent-rag judge`: an optional second stage that has an LLM (Claude, or a local model through
  Ollama) read the results behind each alarm and say whether they got worse than known-good
  queries. Cached, with `--estimate` and `--max-usd`.
- `silent-rag demo` runs on bundled real NFCorpus logs: no download, no benchmark dependencies.
- MCP server (`silent-rag mcp`, extra `[mcp]`) with fit, check, burn-in and demo tools.
- GitHub Action (`uses: Srikarmk/silent-rag@v1`): checks a log in CI, fails on an alarm, uploads
  the HTML report.
- `--version`. The baseline file format is unchanged (`silent-rag-monitor/1`), so 0.3 baselines
  load as they are.

## 0.3.1 and earlier

Published from [Silent-RAG-Failures](https://github.com/Srikarmk/Silent-RAG-Failures):
0.2.0 `fit`/`check`, 0.3.0 burn-in, HTML reports, the Python API and the docs page,
0.3.1 a quieter burn-in warning.
