"""`silent-rag judge`: an LLM reads the results behind an alarm and says whether they got worse.

The score checks see change, not damage: a good model upgrade trips them too. The judge
measures quality. For each window it samples queries, asks a model whether each of the
top `depth` documents is relevant to its query, and scores the window by the share judged
irrelevant. It compares that with the same judge on a sample of known-good queries, and
confirms the alarm only when the window is worse by a clear margin (one-sided Welch t-test
on per-query irrelevant shares, p < 0.05, and at least `min_diff` worse).

In the Silent-RAG-Failures benchmark this two-stage setup (cheap check first, judge on the
flagged windows) caught 54.1% of harmful windows instead of 39.0%, with 5.2% false alarms
instead of 13.3%, at about a third of the cost of judging every window. That was measured
on NFCorpus only, with a local Qwen3 30B-A3B judge and a prompt written for medical
abstracts; the prompt here is general, so treat the judge's verdicts as a second opinion,
not ground truth.

The judge needs text the score checks don't: each log line also carries the query and its
top documents, in rank order.

    {"query_id": "q1", "scores": [0.71, ...], "query": "how do I reset...", "docs": ["Reset a forgotten...", ...]}

Models: `claude-haiku-5-5` (default), any model in PRICES, or `ollama:<name>` for a local
model through Ollama (free, nothing leaves the machine). Claude needs `pip install
'silent-rag[judge]'` and credentials (`ant auth login`, or ANTHROPIC_API_KEY). Every
judgement is cached by model, prompt and exact text, so a rerun never pays twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

PROMPT_VERSION = "1"
SYSTEM = (
    "You judge results from a search engine{domain}. You get a user's query and one retrieved "
    "document. The document is relevant only if it directly addresses the specific subject of the "
    "query, so that someone answering the query would use it. Sharing a broad topic is not enough. "
    "Say relevant only when the connection is specific."
)
SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}},
    "required": ["relevant"],
    "additionalProperties": False,
}
# $ per million tokens (input, output), prompts up to 100K tokens
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
DEFAULT_MODEL = "claude-haiku-5-5"
OLLAMA = "ollama:"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"
QUERIES = 100
DEPTH = 5
MIN_DIFF = 0.05
ALPHA = 0.05


def is_local(model: str) -> bool:
    return model.startswith(OLLAMA) and len(model) > len(OLLAMA)


def check_model(model: str) -> None:
    if not (model in PRICES or is_local(model)):
        raise ValueError(f"unknown judge model {model!r}: use one of {', '.join(PRICES)} or ollama:<name>")


@dataclass
class Judgement:
    relevant: bool | None  # None: no verdict (refusal, cut off, unparseable)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if is_local(model):
        return 0.0
    p_in, p_out = PRICES[model]
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


def system_prompt(domain: str | None) -> str:
    return SYSTEM.format(domain=f" over {domain}" if domain else "")


def key(model: str, system: str, query: str, doc: str) -> str:
    return hashlib.sha256("\0".join([model, PROMPT_VERSION, system, query, doc]).encode()).hexdigest()


def user_turn(query: str, doc: str) -> str:
    return f"<query>\n{query}\n</query>\n\n<document>\n{doc}\n</document>"


class Cache:
    """sqlite, keyed by model, prompt and texts."""

    def __init__(self, path: str | Path | None = None):
        default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "silent-rag" / "judgements.sqlite"
        self.path = Path(path or default)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS judgements (key TEXT PRIMARY KEY, model TEXT, relevant INTEGER, "
                        "input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, created REAL)")

    def get(self, keys: list[str]) -> dict[str, Judgement]:
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            rows = self.db.execute(f"SELECT key, relevant, input_tokens, output_tokens, cost_usd FROM judgements "
                                   f"WHERE key IN ({','.join('?' * len(chunk))})", chunk).fetchall()
            for k, rel, ti, to, c in rows:
                out[k] = Judgement(None if rel is None else bool(rel), ti, to, c)
        return out

    def put(self, model: str, items: dict[str, Judgement]) -> None:
        now = time.time()
        self.db.executemany(
            "INSERT OR REPLACE INTO judgements VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(k, model, None if j.relevant is None else int(j.relevant), j.input_tokens, j.output_tokens,
              j.cost_usd, now) for k, j in items.items()])
        self.db.commit()


class ClaudeJudge:
    def __init__(self, model: str, client=None):
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise ValueError("the Claude judge needs the anthropic package: pip install 'silent-rag[judge]'") from None
            client = anthropic.Anthropic()
        self.model, self.client = model, client

    def __call__(self, system: str, query: str, doc: str) -> Judgement:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": user_turn(query, doc)}],
        )
        usage = message.usage
        j = Judgement(None, usage.input_tokens, usage.output_tokens,
                      cost(self.model, usage.input_tokens, usage.output_tokens))
        if message.stop_reason != "end_turn":  # refusal or cut off: billed, but no verdict
            return j
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            j.relevant = bool(json.loads(text)["relevant"])
        except (ValueError, KeyError, TypeError):
            pass
        return j


class OllamaJudge:
    """A local model through Ollama: same prompt and schema, temperature 0, thinking off."""

    def __init__(self, model: str, url: str = OLLAMA_URL, timeout: float = 600.0):
        self.model, self.url, self.timeout = model, url, timeout

    def __call__(self, system: str, query: str, doc: str) -> Judgement:
        body = {
            "model": self.model.removeprefix(OLLAMA),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_turn(query, doc)}],
            "format": SCHEMA, "stream": False, "think": False, "options": {"temperature": 0},
        }
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except OSError as e:
            raise ValueError(f"couldn't reach Ollama at {self.url} ({e}); is `ollama serve` running?") from None
        j = Judgement(None, out.get("prompt_eval_count", 0), out.get("eval_count", 0), 0.0)
        try:
            j.relevant = bool(json.loads(out["message"]["content"])["relevant"])
        except (ValueError, KeyError, TypeError):
            pass
        return j


def make_judge(model: str):
    check_model(model)
    return OllamaJudge(model) if is_local(model) else ClaudeJudge(model)


def estimate(pairs: list[tuple[str, str]], model: str, system: str, output_tokens: int = 120) -> float:
    """Dollars for judging `pairs`, from text length (~4 characters a token)."""
    chars = sum(len(q) + len(d) + len(system) + 60 for q, d in pairs)
    return cost(model, int(chars / 4), len(pairs) * output_tokens)


@dataclass
class TextLog:
    queries: list[str]
    docs: list[list[str]]


def read_texts(path: str | Path, depth: int = DEPTH) -> TextLog:
    """The `query` and `docs` fields of a JSONL log, line for line with read_log."""
    queries, docs = [], []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            q, d = row.get("query"), row.get("docs")
            if not isinstance(q, str) or not isinstance(d, list) or len(d) < depth \
                    or not all(isinstance(x, str) for x in d[:depth]):
                raise ValueError(f"{path}:{n}: the judge needs `query` (text) and `docs` (the top {depth} "
                                 "document texts, in rank order) on every line")
            queries.append(q)
            docs.append(d[:depth])
    return TextLog(queries, docs)


def sample(n: int, k: int, seed: int) -> np.ndarray:
    idx = np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(idx, k, replace=False)) if n > k else idx


def irrelevant_shares(texts: TextLog, idx, depth: int, judgements: dict[str, Judgement], model: str,
                      system: str) -> np.ndarray:
    """Per query, the share of its judged documents that came back irrelevant."""
    out = []
    for i in idx:
        verdicts = [judgements[key(model, system, texts.queries[i], d)].relevant for d in texts.docs[i][:depth]]
        got = [v for v in verdicts if v is not None]
        if got:
            out.append(1 - sum(got) / len(got))
    return np.array(out)


def run(pairs: list[tuple[str, str]], model: str, system: str, cache: Cache, judge=None,
        progress=None) -> dict[str, Judgement]:
    keys = [key(model, system, q, d) for q, d in pairs]
    have = cache.get(keys)
    todo = {k: p for k, p in zip(keys, pairs) if k not in have}
    if todo:
        judge = judge or make_judge(model)
        new = {}
        for k, (q, d) in todo.items():
            new[k] = judge(system, q, d)
            if len(new) % 50 == 0:
                cache.put(model, new)
                if progress:
                    progress(len(new), len(todo))
        cache.put(model, new)
        have.update(new)
    return have


@dataclass
class Verdict:
    window: int  # 1-based, as in the check report
    irrelevant: float
    reference: float
    p_value: float
    confirmed: bool


def compare(window: np.ndarray, reference: np.ndarray, min_diff: float = MIN_DIFF,
            alpha: float = ALPHA) -> tuple[float, bool]:
    if len(window) < 2 or len(reference) < 2:
        return float("nan"), False
    if np.var(window) == 0 and np.var(reference) == 0:
        p = 0.0 if window.mean() > reference.mean() else 1.0
    else:
        with warnings.catch_warnings():  # one constant sample makes scipy warn about precision, harmlessly
            warnings.simplefilter("ignore", RuntimeWarning)
            p = float(ttest_ind(window, reference, equal_var=False, alternative="greater").pvalue)
    return p, bool(p < alpha and window.mean() - reference.mean() >= min_diff)
