import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import layer_test  # noqa: E402
import tail_forecast  # noqa: E402
import tail_state  # noqa: E402


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(1)
    common = rng.standard_t(4, (700, 1)) * 0.006
    return pd.DataFrame(common + rng.standard_t(4, (700, 12)) * 0.006, index=pd.bdate_range("2010-01-01", periods=700))


def test_states_use_no_future_data(returns):
    changed = returns.copy()
    changed.iloc[500:] *= -3
    np.testing.assert_array_equal(tail_state.states(returns)[:500], tail_state.states(changed)[:500])


def test_features_use_no_future_data(returns):
    changed = returns.copy()
    changed.iloc[500:] *= -3
    columns = ["signal", "tail_size", "correlation", "first_factor", "volatility"]
    a, b = tail_state.features(returns)[columns][:500], tail_state.features(changed)[columns][:500]
    pd.testing.assert_frame_equal(a, b)


def test_states_lie_on_eight_levels(returns):
    s = tail_state.states(returns)
    assert np.isnan(s[:tail_state.WARMUP]).all()
    assert set(np.unique(s[-100:])) <= set(range(8))


def test_target_is_the_correlation_of_the_next_21_days(returns):
    f = tail_state.features(returns)
    c = np.corrcoef(returns.to_numpy()[301:322].T)
    assert f.next_correlation.iloc[300] == pytest.approx(c[np.triu_indices(12, 1)].mean())
    assert f.change_ahead.iloc[300] == pytest.approx(f.correlation.iloc[321] - f.correlation.iloc[300])


def test_identical_states_give_zero_distance():
    assert tail_state.graph_features(np.tile(np.arange(16.0) % 8, (10, 1)))[3] == 0


def test_forecast_uses_only_data_older_than_the_gap():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((900, 2))
    y = x @ [1.0, -2.0] + rng.standard_normal(900)
    days = np.arange(600, 663)
    before = tail_forecast.forecast(y, x, days)[days]
    y[600 - tail_forecast.GAP:] = 1e6
    np.testing.assert_allclose(tail_forecast.forecast(y, x, days)[days], before)


def test_forecast_equals_least_squares():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((400, 3))
    y = x @ [1.0, 0.5, -1.0] + 2 + rng.standard_normal(400)
    t = 300
    a = np.c_[np.ones(400), x]
    b = np.linalg.lstsq(a[:t - tail_forecast.GAP], y[:t - tail_forecast.GAP], rcond=None)[0]
    assert tail_forecast.forecast(y, x, np.array([t]))[t] == pytest.approx(a[t] @ b)


def test_leftover_removes_what_simple_statistics_explain():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1500, 3))
    left = tail_forecast.leftover(x @ [1.0, 2.0, 3.0], x)
    assert np.isnan(left[:504]).all()
    np.testing.assert_allclose(left[504:], 0, atol=1e-9)


@pytest.mark.parametrize("base, planted, low, high", [(0.3, True, 0.6, 1), (0.3, False, 0, 0.1), (0.95, True, 0, 0.1)])
def test_detector_finds_a_source_only_when_other_markets_revert(base, planted, low, high):
    rng = np.random.default_rng(5)
    hits = [layer_test.label(*layer_test.simulated(base, 0.97 if planted else None, rng), seed=s) for s in range(20)]
    assert low <= hits.count("credit_to_equity") / 20 <= high


def test_random_walks_always_pass_the_persistence_limit():
    rng = np.random.default_rng(6)
    walks = rng.standard_normal((2000, 200)).cumsum(1)
    rho = [np.corrcoef(w[:-1], w[1:])[0, 1] for w in walks]
    assert np.mean(np.array(rho) > 0.75) > 0.999


def test_shuffling_keeps_each_day_whole(returns):
    s = layer_test.shuffled(returns, np.random.default_rng(7))
    assert sorted(map(tuple, s.to_numpy())) == sorted(map(tuple, returns.to_numpy()))


def test_the_detector_matches_the_june_run():
    import hashlib
    saved = json.loads((ROOT / "record" / "june-2026" / "run_manifest.json").read_text())["estimator_hashes"]
    for name in ("lcp_core.py", "cfp_estimator.py", "cfp_robust.py"):
        data = (ROOT / "layers" / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest()[:16] == saved[name]


def test_saved_results_support_the_paper():
    layer = json.loads((ROOT / "results" / "layer_test.json").read_text())
    assert layer["second_rule"]["events_fired"] == 0
    assert layer["persistence"]["shuffled"]["all_above_0.75"] > 0.99
    far = [p for p in layer["planted"] if p["base"] >= 0.85 and p["planted"]]
    assert all(p["credit_named"] < 0.02 for p in far)
    tail = json.loads((ROOT / "results" / "tail_forecast.json").read_text())["history from 1990"]
    assert min(v["p"] for t in tail_forecast.TARGETS for k, v in tail[t].items() if k != "planted") > 0.05


def test_july_loss_came_mostly_from_unequal_training_years():
    r = json.loads((ROOT / "results" / "july_check.json").read_text())["as_in_july"]
    saved = pd.read_csv(ROOT / "record" / "july-2026" / "ladder_results.csv", index_col=0).loc["fwd_dcorr21"]
    assert r["simple"] == pytest.approx(saved.M0_ctrl, abs=5e-4)
    assert r["with_signal"] == pytest.approx(saved.M1_sesl, abs=5e-4)
    assert r["simple"] - r["simple_same_rows"] > 4 * (r["simple_same_rows"] - r["with_signal"])
