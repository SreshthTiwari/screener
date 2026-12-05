"""Integration tests against the real downloaded data + generated results (skipped if not present)."""
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "results/US/events.parquet").exists(), reason="run update + backtest first")


@pytest.fixture(scope="module")
def client():
    from screener.api.app import app
    return TestClient(app)


def test_meta(client):
    m = client.get("/api/meta").json()
    assert set(m["markets"]) == {"US", "IN"} and len(m["strategies"]) == 5 and m["limitations"]


@pytest.mark.parametrize("market", ["US", "IN"])
def test_screen_rows_are_well_formed(client, market):
    d = client.post("/api/screen", json={"market": market}).json()
    assert d["eligible"] > 0
    for r in d["rows"]:
        assert r["state"] in {"QUALIFIED", "BREAKOUT", "READY", "FORMING", "PULLBACK", "CONFIRMED", "INVALIDATED", "OVERSOLD"}
        if r["est"]:
            assert r["est_1w"] is not None and 0 <= r["win_rate"] <= 1
        if r["stop"]: assert r["stop"] < r["price"]


def test_eligibility_thresholds_are_configurable(client):
    base = client.post("/api/screen", json={"market": "US"}).json()
    strict = client.post("/api/screen", json={"market": "US", "eligibility": {"min_price": 100000}}).json()
    assert strict["eligible"] == 0 and strict["rows"] == [] and base["eligible"] > 0


def test_strategy_thresholds_are_configurable(client):
    base = client.post("/api/screen", json={"market": "US"}).json()
    loose = client.post("/api/screen", json={"market": "US", "strategies": {"momentum": {"rs_min": 0, "ret_l1_min": -1, "ret_l2_min": -1, "turn_min": 0, "high_dist": 9, "rsi_lo": 0, "rsi_hi": 100, "ret5_lo": -1, "ret5_hi": 1}}}).json()
    n = lambda d: sum(r["strategy"] == "momentum" for r in d["rows"])
    assert loose["custom_params"] and n(loose) > n(base)


def test_stock_detail(client):
    d = client.post("/api/screen", json={"market": "US"}).json()
    sym = d["rows"][0]["symbol"]
    s = client.post(f"/api/stock/US/{sym}", json={}).json()
    assert len(s["candles"]) > 100 and "EMA20" in s["overlays"] and len(s["strategies"]) == 5
    active = [x for x in s["strategies"] if x["state"]]
    assert active and "estimate" in active[0] and set(active[0]["estimate"]["by_h"]) == {"5", "10", "15", "20", "25"}
    assert client.post("/api/stock/US/NOPE", json={}).status_code == 404


def test_backtest_and_optimization_endpoints(client):
    b = client.get("/api/backtest/US").json()
    row = b["rows"][0]
    assert {"n_signals", "ev_mean", "ev_win_rate", "pf_sharpe", "pf_max_drawdown", "ev_p_touch_up10", "ev_p_end_up10"} <= set(row)
    assert {r["H"] for r in b["rows"]} == {5, 10, 15, 20, 25}
    o = client.get("/api/optimization/US").json()["results"]["momentum"]
    assert "walk_forward" in o and "test" in o
    assert client.get("/api/model/US").json()["lightgbm_retained"] in (True, False)


def test_sectors(client):
    s = client.get("/api/sectors/US").json()
    assert len(s["rows"]) >= 8 and s["heatmap"]["z"]
