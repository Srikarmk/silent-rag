"""The project page's browser port of the monitor (site/monitor.js) against the Python
monitor: same baseline, same log, every score check, scores equal to 1e-9 and the same alarms.
Skipped where node isn't installed."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from silent_rag import monitor as mon
from test_monitor import scores, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@pytest.mark.parametrize("distances", [False, True])
def test_the_page_scores_windows_like_the_cli(tmp_path, capsys, distances):
    base_s = scores(2000, seed=20)
    today_s = np.vstack([scores(300, seed=21), scores(200, shift=-0.04, seed=22), scores(200, shift=0.06, seed=23),
                         scores(33, seed=24)])
    if distances:
        base_s, today_s = 1 - base_s, 1 - today_s
    base = write_jsonl(tmp_path / "base.jsonl", base_s)
    today = write_jsonl(tmp_path / "today.jsonl", today_s)
    b = tmp_path / "b.json"
    flag = ["--distances"] if distances else []
    # the package's own checks; other tests register throwaway detectors in the same registry
    checks = [c for c in mon.available_checks() if c.split("_")[0] in ("qpp", "ks", "psi")]
    assert len(checks) == 17
    assert mon.main(["fit", "--log", str(base), "--out", str(b), "--window", "50", "--calibration-windows", "100",
                     "--checks", ",".join(checks), *flag]) == 0
    assert mon.main(["burnin", "--log", str(today), "--baseline", str(b), "--windows", "5", *flag]) == 0
    capsys.readouterr()
    mon.main(["check", "--log", str(today), "--baseline", str(b), "--json", *flag])
    (tmp_path / "want.json").write_text(capsys.readouterr().out)
    run = subprocess.run(["node", str(ROOT / "tests/check_monitor_js.mjs"), str(b), str(today),
                          str(tmp_path / "want.json"), *flag], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads((tmp_path / "want.json").read_text())["windows"]
