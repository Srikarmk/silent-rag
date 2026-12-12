"""The monitor on synthetic score logs: parsing, thresholds, alarms, the CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from silent_rag import monitor as mon
from silent_rag.monitor import Monitor, make_log, read_log


def scores(n, shift=0.0, seed=0):
    """n queries' top-10 scores, high to low: a top-1 around 0.6 and shrinking gaps below it."""
    rng = np.random.default_rng(seed)
    top1 = rng.normal(0.6, 0.08, n) + shift
    gaps = rng.exponential(0.02, (n, 9))
    return np.column_stack([top1, top1[:, None] - gaps.cumsum(axis=1)])


def write_jsonl(path, s, **extra):
    with open(path, "w") as f:
        for i, row in enumerate(s):
            f.write(json.dumps({"query_id": f"q{i}", "scores": list(map(float, row)), **extra}) + "\n")
    return path


@pytest.fixture(scope="module")
def fitted():
    return Monitor.fit(make_log(scores(2000)), window=100)


def test_clean_traffic_alarms_at_about_the_chosen_rate(fitted):
    results = fitted.check(make_log(scores(10_000, seed=1)))
    for name in fitted.thresholds:
        rate = np.mean([r.alarms[name] for r in results])
        assert rate <= 0.12, (name, rate)


def test_falling_scores_alarm_and_read_as_a_fall(fitted):
    results = fitted.check(make_log(scores(300, shift=-0.05, seed=2)))
    assert all(r.alarms["qpp_max"] for r in results)
    assert all(r.reading().startswith("Top scores fell") for r in results)


def test_rising_scores_alarm_on_the_distribution_checks_not_qpp_max(fitted):
    results = fitted.check(make_log(scores(300, shift=0.1, seed=3)))
    assert not any(r.alarms["qpp_max"] for r in results)
    assert all(r.alarms["ks_top1"] for r in results)
    assert all(r.reading().startswith("Scores rose") for r in results)


def test_no_alarm_reads_as_none():
    assert mon.interpret({"qpp_max": False, "ks_top1": False}, 0.3) == "No alarm."


def test_a_small_move_with_a_shape_alarm_reads_as_a_changed_distribution():
    text = mon.interpret({"qpp_max": False, "psi_mean10": True}, 0.004, top1_noise=0.01)
    assert text.startswith("The score distribution changed")


def test_save_and_load_give_the_same_answers(fitted, tmp_path):
    fitted.save(tmp_path / "b.json")
    loaded = Monitor.load(tmp_path / "b.json")
    log = make_log(scores(300, shift=-0.02, seed=4))
    a, b = fitted.check(log), loaded.check(log)
    assert loaded.thresholds == fitted.thresholds and loaded.top1_noise == fitted.top1_noise
    for x, y in zip(a, b):
        assert x.alarms == y.alarms
        assert x.scores == pytest.approx(y.scores, abs=1e-5)


def test_windows_are_consecutive_and_a_partial_one_is_left_out(fitted):
    results = fitted.check(make_log(scores(250, seed=5)))
    assert [(r.start, r.end) for r in results] == [(0, 100), (100, 200)]


def test_times_label_the_windows(fitted):
    log = make_log(scores(100, seed=6), times=[f"t{i}" for i in range(100)])
    r = fitted.check(log)[0]
    assert (r.first_time, r.last_time) == ("t0", "t99")


def test_read_log_jsonl_parquet_and_csv_agree(tmp_path):
    s = scores(30)
    a = read_log(write_jsonl(tmp_path / "a.jsonl", s))
    df = pd.DataFrame({"query_id": [f"q{i}" for i in range(30)], "scores": [list(r) for r in s]})
    df.to_parquet(tmp_path / "a.parquet")
    df.assign(scores=df.scores.map(json.dumps)).to_csv(tmp_path / "a.csv", index=False)
    for other in (read_log(tmp_path / "a.parquet"), read_log(tmp_path / "a.csv")):
        assert other.query_ids == a.query_ids
        np.testing.assert_allclose(other.scores, a.scores)


def test_only_the_top_10_are_kept(tmp_path):
    deep = np.column_stack([scores(5), np.full((5, 5), -1.0)])
    assert read_log(write_jsonl(tmp_path / "d.jsonl", deep)).scores.shape == (5, 10)


def test_distances_are_negated(tmp_path):
    s = scores(5)
    log = read_log(write_jsonl(tmp_path / "d.jsonl", -s), distances=True)
    np.testing.assert_allclose(log.scores, s)


@pytest.mark.parametrize("row, message", [
    ([0.5] * 9, "need the top 10"),
    ([0.1 * i for i in range(10)], "isn't sorted high to low"),
    ([float("nan")] + [0.5] * 9, "non-finite"),
])
def test_bad_rows_are_refused(row, message):
    with pytest.raises(ValueError, match=message):
        make_log([row])


def test_a_bad_json_line_is_reported_with_its_number(tmp_path):
    p = write_jsonl(tmp_path / "x.jsonl", scores(2))
    with open(p, "a") as f:
        f.write("{not json\n")
    with pytest.raises(ValueError, match=r"x.jsonl:3: not valid JSON"):
        read_log(p)


def test_fit_refuses_too_small_a_baseline_and_unknown_checks():
    with pytest.raises(ValueError, match="needs at least 200"):
        Monitor.fit(make_log(scores(150)))
    with pytest.raises(ValueError, match="unknown check 'nope'"):
        Monitor.fit(make_log(scores(400)), checks=["nope"])
    # permutation variants and checks that need a model aren't offered
    with pytest.raises(ValueError, match="unknown check"):
        Monitor.fit(make_log(scores(400)), checks=["ks_top1_perm"])
    assert "re_embed" not in mon.available_checks() and "qpp_max" in mon.available_checks()


def test_a_small_baseline_warns():
    assert Monitor.fit(make_log(scores(400)), calibration_windows=50).warnings()
    assert not Monitor.fit(make_log(scores(1200)), calibration_windows=50).warnings()


def test_load_refuses_a_file_that_is_not_a_baseline(tmp_path):
    (tmp_path / "x.json").write_text('{"a": 1}')
    with pytest.raises(ValueError, match="not a silent-rag-monitor/1 baseline"):
        Monitor.load(tmp_path / "x.json")


def test_the_monitor_imports_without_the_benchmark_stack():
    import subprocess
    import sys

    code = ("import sys, silent_rag.monitor; "
            "print([m for m in ('torch', 'sentence_transformers', 'faiss', 'datasets', 'yaml') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_cli_exit_codes(tmp_path, capsys):
    base = write_jsonl(tmp_path / "base.jsonl", scores(1200))
    b = tmp_path / "b.json"
    assert mon.main(["fit", "--log", str(base), "--out", str(b), "--calibration-windows", "100"]) == 0
    clean = write_jsonl(tmp_path / "clean.jsonl", scores(100, seed=9))
    fell = write_jsonl(tmp_path / "fell.jsonl", scores(200, shift=-0.08, seed=9))
    assert mon.main(["check", "--log", str(fell), "--baseline", str(b)]) == 1
    assert "Top scores fell" in capsys.readouterr().out
    code = mon.main(["check", "--log", str(clean), "--baseline", str(b), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == (1 if out["windows"][0]["alarm"] else 0)
    assert set(out["windows"][0]["scores"]) == set(mon.DEFAULT_CHECKS)
    assert mon.main(["check", "--log", str(tmp_path / "missing.jsonl"), "--baseline", str(b)]) == 2
    assert "no such file" in capsys.readouterr().err


# --- the Python API: score lists in, no files ---

def test_fit_and_check_take_plain_score_lists(fitted):
    m = Monitor.fit([list(row) for row in scores(1000)], window=100, calibration_windows=100)
    results = m.check(scores(250, seed=4).tolist())
    assert len(results) == 2
    assert set(results[0].scores) == set(m.thresholds)


def test_check_window_scores_exactly_one_window(fitted):
    s = scores(100, shift=-0.05, seed=5)
    r = fitted.check_window(s)
    assert r.alarms["qpp_max"] and r.start == 0 and r.end == 100
    assert r.scores == fitted.check(make_log(s))[0].scores
    with pytest.raises(ValueError, match="a window has 100 queries"):
        fitted.check_window(scores(99))


def test_the_monitor_is_importable_from_the_package():
    import silent_rag

    assert silent_rag.Monitor is Monitor
    with pytest.raises(AttributeError):
        silent_rag.nothing_here


# --- burn-in ---

def fresh(**kw):
    return Monitor.fit(make_log(scores(2000)), window=100, calibration_windows=200, **kw)


def test_burn_in_follows_a_harmless_level_change():
    # live traffic sits a little lower than the baseline week; nothing is broken
    m = fresh()
    live = scores(6000, shift=-0.012, seed=6)
    before = np.mean([r.alarms["qpp_max"] for r in m.check(live[1000:])])
    m.burn_in(live[:1000])
    after = np.mean([r.alarms["qpp_max"] for r in m.check(live[1000:])])
    assert before > 0.1 and after < 0.08, (before, after)
    assert m.burned_in and m.meta["burn_in"]["windows"] == 10


def test_burn_in_still_catches_a_real_fall():
    m = fresh()
    m.burn_in(scores(1000, seed=7))
    assert all(r.alarms["qpp_max"] for r in m.check(scores(300, shift=-0.05, seed=8)))


def test_burn_in_twice_starts_from_the_fit_thresholds():
    m = fresh()
    fit = dict(m.thresholds)
    m.burn_in(scores(1000, shift=-0.03, seed=9))
    once = dict(m.thresholds)
    m.burn_in(scores(1000, shift=-0.03, seed=9))
    assert m.thresholds == pytest.approx(once)
    assert m.meta["burn_in"]["fit_thresholds"] == fit


def test_burn_in_warns_when_the_burn_in_already_alarms():
    m = fresh()
    warnings = m.burn_in(scores(1000, shift=-0.08, seed=10))
    assert warnings and "most burn-in windows already alarm" in warnings[0] and "qpp_max" in warnings[0]


def test_a_clean_burn_in_does_not_warn():
    # a few windows over a 5% threshold is normal; only a shifted level should warn
    m = fresh()
    assert all(m.burn_in(scores(1000, seed=s)) == [] for s in range(30, 50))


def test_burn_in_refuses_too_little_traffic():
    m = fresh()
    with pytest.raises(ValueError, match="needs 10"):
        m.burn_in(scores(900, seed=11))
    with pytest.raises(ValueError, match=">= 5"):
        m.burn_in(scores(1000, seed=11), windows=3)


def test_burn_in_survives_save_and_load(tmp_path):
    m = fresh()
    m.burn_in(scores(1000, shift=-0.02, seed=12))
    m.save(tmp_path / "b.json")
    loaded = Monitor.load(tmp_path / "b.json")
    assert loaded.thresholds == pytest.approx(m.thresholds) and loaded.burned_in


# --- HTML report and the new CLI commands ---

def test_html_report_is_self_contained_and_marks_alarms(fitted):
    results = fitted.check(np.vstack([scores(300, seed=13), scores(200, shift=-0.06, seed=14)]))
    page = mon.html_report(fitted, results, 0, "today.jsonl")
    n = sum(r.alarm for r in results)
    assert page.startswith("<!DOCTYPE html>") and f"{n} of 5 windows alarmed" in page
    assert page.count("<svg") == len(fitted.thresholds)
    assert "<script" not in page and "http" not in page.split("</style>")[1]


def test_cli_burnin_and_html(tmp_path, capsys):
    base = write_jsonl(tmp_path / "base.jsonl", scores(2000))
    b = tmp_path / "b.json"
    assert mon.main(["fit", "--log", str(base), "--out", str(b), "--calibration-windows", "100"]) == 0
    live = write_jsonl(tmp_path / "live.jsonl", scores(1000, shift=-0.01, seed=15))
    assert mon.main(["burnin", "--log", str(live), "--baseline", str(b), "--out", str(tmp_path / "b2.json")]) == 0
    assert "->" in capsys.readouterr().out
    assert Monitor.load(tmp_path / "b2.json").burned_in and not Monitor.load(b).burned_in
    page = tmp_path / "r.html"
    mon.main(["check", "--log", str(live), "--baseline", str(tmp_path / "b2.json"), "--html", str(page)])
    assert "<svg" in page.read_text()
    assert mon.main(["burnin", "--log", str(base), "--baseline", str(b), "--windows", "2"]) == 2
