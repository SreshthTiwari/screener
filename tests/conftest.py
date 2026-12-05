import numpy as np, pandas as pd, pytest
from screener.indicators.panel import Panel
from screener.config import load_config


def synth_panel(T=700, N=24, seed=1, trend=0.0004):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=T)
    tick = [f"T{i:02d}" for i in range(N)]
    ret = rng.normal(trend, 0.02, (T, N))
    c = 50 * np.exp(np.cumsum(ret, 0))
    o = np.r_[c[:1], c[:-1]] * (1 + rng.normal(0, 0.004, (T, N)))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, (T, N))))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, (T, N))))
    v = rng.integers(2e5, 2e6, (T, N)).astype(float)
    f = lambda a: pd.DataFrame(a, index=dates, columns=tick)
    bench = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, T))), index=dates)
    sec = pd.Series(["A" if i % 3 == 0 else "B" if i % 3 == 1 else "C" for i in range(N)], index=tick)
    shares = pd.Series(1e8, index=tick)
    return Panel("US", f(o), f(h), f(l), f(c), f(c), f(v), shares, sec, bench, None, load_config())


@pytest.fixture(scope="session")
def panel():
    return synth_panel()
