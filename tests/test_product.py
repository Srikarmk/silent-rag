"""The 1.0 additions: the bundled demo, the judge (with a fake model), the CLI and the MCP server."""

import json
import subprocess
import sys

import numpy as np
import pytest

from silent_rag import __version__, judge as J
from silent_rag import monitor as mon
from silent_rag.demo import data_path
from test_monitor import scores, write_jsonl

# what the benchmark's own demo printed on these logs: clean, clean, partial upgrade x2,
# no normalization x2, harmless full switch x2 (the second of which alarms)
DEMO_ALARMS = [False, False, True, True, True, True, False, True]


def test_the_bundled_demo_reproduces_the_benchmark(capsys):
    assert mon.main(["demo"]) == 0
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("| ") and "condition" not in line
            and line.count("|") == 5]
    assert [r.rstrip(" |").endswith("ALARM") for r in rows] == DEMO_ALARMS
    assert "+0.242" in out


def test_the_demo_writes_files_you_can_check(tmp_path, capsys):
    assert mon.main(["demo", "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    code = mon.main(["check", "--log", str(tmp_path / "today.jsonl"), "--baseline", str(tmp_path / "baseline.json"),
                     "--json"])
    assert code == 1
    alarms = [w["alarm"] for w in json.loads(capsys.readouterr().out)["windows"]]
    assert alarms == DEMO_ALARMS


def test_version_and_both_command_names():
    import shutil
    from pathlib import Path

    def script(name):  # the venv's script, even when its bin folder isn't on PATH
        here = Path(sys.executable).parent / name
        return str(here) if here.exists() or here.with_suffix(".exe").exists() else shutil.which(name)

    for cmd in ([script("silent-rag")], [script("silent-rag-monitor")], [sys.executable, "-m", "silent_rag"]):
        out = subprocess.run([*cmd, "--version"], capture_output=True, text=True, check=True).stdout
        assert out.strip() == f"silent-rag {__version__}"


def test_package_version_matches_pyproject():
    import re
    from pathlib import Path

    # tomllib is 3.11+, and the package supports 3.10
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    project = re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)
    server = json.loads((Path(__file__).parents[1] / "server.json").read_text())
    assert __version__ == project == server["version"] == server["packages"][0]["version"]


# judge


class FakeJudge:
    """Relevant unless the document text says 'junk'. Counts calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, system, query, doc):
        self.calls += 1
        return J.Judgement(relevant="junk" not in doc, input_tokens=100, output_tokens=10,
                           cost_usd=J.cost("claude-haiku-5-5", 100, 10))


def text_log(path, s, junk_from=None, junk_share=0.6):
    """A log with query and doc text; from query `junk_from` on, `junk_share` of the docs are junk."""
    with open(path, "w") as f:
        for i, row in enumerate(s):
            bad = junk_from is not None and i >= junk_from
            docs = [f"doc {i}-{k}" + (" junk" if bad and k < round(5 * junk_share) else "") for k in range(10)]
            f.write(json.dumps({"query_id": f"q{i}", "scores": list(map(float, row)),
                                "query": f"question {i}", "docs": docs}) + "\n")
    return path


@pytest.fixture
def judge_setup(tmp_path, monkeypatch):
    fake = FakeJudge()
    monkeypatch.setattr(J, "make_judge", lambda model: fake)
    base = text_log(tmp_path / "base.jsonl", scores(2000))
    b = tmp_path / "baseline.json"
    assert mon.main(["fit", "--log", str(base), "--out", str(b), "--calibration-windows", "100"]) == 0
    # 300 healthy queries, then 200 whose scores fell and whose results turned to junk
    s = np.vstack([scores(300, seed=3), scores(200, shift=-0.15, seed=4)])
    return fake, base, b, tmp_path, s


def test_judge_confirms_a_window_that_got_worse(judge_setup, capsys):
    fake, base, b, tmp, s = judge_setup
    today = text_log(tmp / "today.jsonl", s, junk_from=300)
    capsys.readouterr()
    code = mon.main(["judge", "--log", str(today), "--baseline", str(b), "--reference", str(base),
                     "--cache", str(tmp / "c.sqlite"), "--json", "--queries", "40"])
    out = json.loads(capsys.readouterr().out)
    assert code == 1
    worse = {v["window"]: v["confirmed"] for v in out["windows"]}
    assert worse[4] and worse[5]
    assert out["reference_irrelevant"] == 0.0


def test_judge_dismisses_an_alarm_whose_results_are_fine(judge_setup, capsys):
    fake, base, b, tmp, s = judge_setup
    today = text_log(tmp / "today.jsonl", s)  # scores fell, documents still relevant
    capsys.readouterr()
    code = mon.main(["judge", "--log", str(today), "--baseline", str(b), "--reference", str(base),
                     "--cache", str(tmp / "c.sqlite"), "--queries", "40"])
    assert code == 0
    assert "not worse" in capsys.readouterr().out


def test_judge_caches_and_estimates_without_calling(judge_setup, capsys):
    fake, base, b, tmp, s = judge_setup
    today = text_log(tmp / "today.jsonl", s, junk_from=300)
    args = ["judge", "--log", str(today), "--baseline", str(b), "--reference", str(base),
            "--cache", str(tmp / "c.sqlite"), "--queries", "20"]
    assert mon.main([*args, "--estimate"]) == 0
    assert fake.calls == 0
    assert "estimated $" in capsys.readouterr().err
    mon.main(args)
    first = fake.calls
    assert first > 0
    mon.main(args)
    assert fake.calls == first  # everything came from the cache


def test_judge_refuses_over_budget_and_without_text(judge_setup, capsys):
    fake, base, b, tmp, s = judge_setup
    today = text_log(tmp / "today.jsonl", s, junk_from=300)
    assert mon.main(["judge", "--log", str(today), "--baseline", str(b), "--reference", str(base),
                     "--cache", str(tmp / "c.sqlite"), "--max-usd", "0"]) == 2
    assert "over --max-usd" in capsys.readouterr().err
    bare = write_jsonl(tmp / "bare.jsonl", s)
    assert mon.main(["judge", "--log", str(bare), "--baseline", str(b), "--reference", str(base),
                     "--cache", str(tmp / "c.sqlite")]) == 2
    assert "needs `query`" in capsys.readouterr().err
    assert fake.calls == 0


def test_judge_rejects_unknown_models():
    with pytest.raises(ValueError, match="unknown judge model"):
        J.check_model("gpt-something")
    J.check_model("ollama:qwen3:30b-a3b")
    assert J.cost("ollama:qwen3:30b-a3b", 10**6, 10**6) == 0.0
    assert J.cost("claude-haiku-5-5", 10**6, 10**6) == pytest.approx(0.60)


def test_compare_needs_both_significance_and_size():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.4, 0.6, 100)
    assert J.compare(ref + 0.2, ref)[1] is True
    assert J.compare(ref + 0.02, ref)[1] is False  # significant-looking but under min_diff
    assert J.compare(ref, ref)[1] is False


class FakeMessage:
    def __init__(self, text, stop="end_turn"):
        from types import SimpleNamespace

        self.stop_reason = stop
        self.content = [SimpleNamespace(type="text", text=text)]
        self.usage = SimpleNamespace(input_tokens=200, output_tokens=20)


class FakeClient:
    def __init__(self, reply):
        self.reply, self.sent = reply, None
        self.messages = self

    def create(self, **kwargs):
        self.sent = kwargs
        return self.reply


def test_claude_judge_request_and_parsing():
    client = FakeClient(FakeMessage('{"relevant": true}'))
    j = J.ClaudeJudge("claude-haiku-5-5", client)(J.system_prompt("recipes"), "q", "d")
    assert j.relevant is True and j.cost_usd > 0
    sent = client.sent
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["output_config"]["format"]["schema"] == J.SCHEMA
    assert "over recipes" in sent["system"]
    assert "thinking" not in sent and "temperature" not in sent
    refused = J.ClaudeJudge("claude-haiku-5-5", FakeClient(FakeMessage("", stop="refusal")))("s", "q", "d")
    assert refused.relevant is None and refused.cost_usd > 0


# MCP




@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_mcp_tools(tmp_path):
    pytest.importorskip("mcp")
    from mcp import Client

    from silent_rag.mcp_server import mcp

    base = write_jsonl(tmp_path / "base.jsonl", scores(2000))
    fell = write_jsonl(tmp_path / "fell.jsonl", scores(300, shift=-0.15, seed=5))
    async with Client(mcp, raise_exceptions=True) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert set(tools) == {"fit_baseline", "check_log", "check_scores", "burn_in", "demo"}
        for t in tools.values():
            assert t.description.startswith("Use ") and len(t.description) < 320
            assert t.annotations.destructive_hint is False and t.annotations.open_world_hint is False
        assert tools["check_log"].annotations.read_only_hint is True

        res = await c.call_tool("fit_baseline", {"log_path": str(base), "out_path": str(tmp_path / "b.json")})
        assert not res.is_error and set(res.structured_content["thresholds"]) == set(mon.DEFAULT_CHECKS)

        res = await c.call_tool("check_log", {"log_path": str(fell), "baseline_path": str(tmp_path / "b.json")})
        assert res.structured_content["alarmed_windows"] == [1, 2, 3]

        one = scores(100, seed=6).tolist()
        res = await c.call_tool("check_scores", {"scores": one, "baseline_path": str(tmp_path / "b.json")})
        assert not res.is_error and "alarm" in res.structured_content

        res = await c.call_tool("demo", {})
        assert [w["alarm"] for w in res.structured_content["windows"]] == DEMO_ALARMS

        res = await c.call_tool("check_log", {"log_path": str(tmp_path / "nope.jsonl"),
                                              "baseline_path": str(tmp_path / "b.json")})
        assert res.is_error and "no such file" in res.content[0].text


def test_demo_data_is_scores_only():
    """The bundled logs carry query ids and scores, no NFCorpus text."""
    for name in ("baseline.jsonl", "today.jsonl"):
        first = json.loads(data_path(name).read_text().splitlines()[0])
        assert set(first) == {"query_id", "scores"}
