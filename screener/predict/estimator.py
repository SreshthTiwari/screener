"""Expected-return estimation from historical conditional returns of comparable setups.

Hierarchy (empirical-Bayes style shrinkage; every level falls back to the one above it when its sample is small):

   timing-matched random-selection mean  (no-skill prior, same dates as the strategy's own signals)
        └─ strategy/state group mean          weight  w_g = n_eff / (n_eff + k_group)
              └─ k-nearest comparable setups   weight  w_l = k_eff / (k_eff + k_local)
                    (nearest in standardised feature space: RS rank, 20d return, ATR%, RVOL, RSI, dist-to-high, regime)

n_eff discounts clustering: events on the same ISO week share market moves, so
n_eff = Kish effective size over weekly clusters = (sum n_c)^2 / sum n_c^2.
All outputs are ESTIMATES of historical conditional outcomes — not guarantees."""
from __future__ import annotations
import numpy as np, pandas as pd

from ..config import HORIZONS, WEEKS

KNN_FEATURES = ["rs_pct", "ret20", "atr_pct", "rvol", "rsi14", "dist_high", "px_ema20", "bench_trend"]
UP = (0.05, 0.10, 0.20, 0.30)


def kish(cl: np.ndarray) -> float:
    _, c = np.unique(cl, return_counts=True)
    return float(c.sum() ** 2 / (c ** 2).sum())


class Group:
    def __init__(self, df: pd.DataFrame, feat_cols=KNN_FEATURES):
        self.df = df
        self.n = len(df)
        self.cluster = (df["date"].dt.isocalendar().year.astype(int) * 100 + df["date"].dt.isocalendar().week.astype(int)).to_numpy()
        self.n_eff = kish(self.cluster) if self.n else 0.0
        self.Y = df[[f"net_{h}" for h in HORIZONS]].to_numpy(float)
        self.M = df[[f"mfe_{h}" for h in HORIZONS]].to_numpy(float)
        self.A = df[[f"mae_{h}" for h in HORIZONS]].to_numpy(float)
        X = df[feat_cols].to_numpy(float)
        self.mu = np.nanmedian(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.X = np.nan_to_num((X - self.mu) / self.sd, nan=0.0)
        self.feat_cols = feat_cols


class Estimator:
    def __init__(self, events: pd.DataFrame, k_group: float = 20.0, k_local: float = 40.0, K: int = 120, use_knn: bool = True):
        self.k_group, self.k_local, self.K, self.use_knn = k_group, k_local, K, use_knn
        ev = events[events["net_5"].notna() | events["net_25"].notna()]
        rnd = ev[ev.strategy.str.startswith("random|")]
        self.rand_mean = {s: g[[f"net_{h}" for h in HORIZONS]].mean().to_numpy() for s, g in rnd.groupby(rnd.strategy.str.split("|").str[1])}
        self.rand_all = rnd[[f"net_{h}" for h in HORIZONS]].mean().to_numpy() if len(rnd) else np.zeros(len(HORIZONS))
        self.groups: dict[tuple, Group] = {}
        for (s, st), g in ev[~ev.strategy.str.startswith("random|") & ~ev.strategy.str.startswith("base_")].groupby(["strategy", "state"]):
            self.groups[(s, st)] = Group(g.reset_index(drop=True))

    def prior(self, strategy: str) -> np.ndarray:
        base = strategy.split("+")[0]
        return self.rand_mean.get(base, self.rand_all)

    def estimate(self, strategy: str, state: str, x: dict | None) -> dict | None:
        g = self.groups.get((strategy, state))
        if g is None or g.n == 0:
            return None
        pri = self.prior(strategy)
        w_g = g.n_eff / (g.n_eff + self.k_group)
        out = {"n": g.n, "n_eff": round(g.n_eff, 1), "k": 0, "by_h": {}}
        rows = np.arange(g.n)
        k_eff_ratio = g.n_eff / g.n
        if self.use_knn and x is not None and g.n >= 40:
            q = np.nan_to_num((np.array([x.get(c, np.nan) for c in g.feat_cols], float) - g.mu) / g.sd, nan=0.0)
            d = ((g.X - q) ** 2).sum(1)
            rows = np.argsort(d)[: min(self.K, g.n)]
            out["k"] = int(len(rows))
        for hi, H in enumerate(HORIZONS):
            ya = g.Y[:, hi]; ok = ~np.isnan(ya)
            if ok.sum() < 5:
                continue
            mg = np.nanmean(ya)
            mu_g = w_g * mg + (1 - w_g) * pri[hi]
            yl = g.Y[rows, hi]; yl = yl[~np.isnan(yl)]
            k_eff = max(len(yl) * k_eff_ratio, 1e-9) if out["k"] else 0.0
            if out["k"]:
                w_l = k_eff / (k_eff + self.k_local)
                mu = w_l * yl.mean() + (1 - w_l) * mu_g
                sd = np.sqrt(w_l * yl.var(ddof=1) + (1 - w_l) * np.nanvar(ya, ddof=1)) if len(yl) > 2 else np.nanstd(ya)
                n_ci = max(k_eff + self.k_local * 0.25, 2)
            else:
                w_l, mu, sd, n_ci = 0.0, mu_g, np.nanstd(ya, ddof=1), max(g.n_eff, 2)
            se = sd / np.sqrt(n_ci)
            def shrink_p(sel_all, sel_loc, kappa):
                pg = np.nanmean(sel_all)
                if not out["k"]:
                    return float(pg)
                pl = np.nanmean(sel_loc)
                kk = max(len(sel_loc) * k_eff_ratio, 1e-9)
                return float((kk * pl + kappa * pg) / (kk + kappa))
            win = shrink_p(ya > 0, yl > 0, 30.0)
            ma, mfe, mae = g.A[:, hi], g.M[:, hi], g.A[:, hi]
            p_end = {f"up{int(t*100)}": shrink_p(ya >= t, (g.Y[rows, hi] >= t), 30.0) for t in UP}
            p_touch = {f"up{int(t*100)}": shrink_p(g.M[:, hi] >= t, g.M[rows, hi] >= t, 30.0) for t in UP}
            p_loss = {f"dn{int(t*100)}": shrink_p(ya <= -t, g.Y[rows, hi] <= -t, 30.0) for t in (0.05, 0.10, 0.20)}
            srt = np.sort(yl if out["k"] and len(yl) >= 30 else ya[ok])
            es = float(srt[: max(1, int(0.1 * len(srt)))].mean())
            q = np.nanpercentile(yl if out["k"] and len(yl) >= 30 else ya, [5, 25, 50, 75, 95])
            out["by_h"][H] = {"week": WEEKS[H], "mean": float(mu), "lo": float(mu - 1.96 * se), "hi": float(mu + 1.96 * se),
                              "group_mean": float(mg), "prior_mean": float(pri[hi]), "median": float(q[2]),
                              "quantiles": [float(v) for v in q], "win": win, "p_end": p_end, "p_touch": p_touch,
                              "p_loss": p_loss, "es10": es, "median_mae": float(np.nanmedian(g.A[rows, hi])),
                              "median_mfe": float(np.nanmedian(g.M[rows, hi])), "sd": float(sd)}
        if not out["by_h"]:
            return None
        # preferred holding period: best expected return per unit of historical downside (expected shortfall)
        sc = {H: v["mean"] / max(abs(v["es10"]), 0.01) for H, v in out["by_h"].items()}
        out["best_h"] = max(sc, key=sc.get)
        out["score"] = sc[out["best_h"]]
        out["scores_by_h"] = sc
        return out

    def distribution(self, strategy: str, state: str, H: int, x: dict | None) -> list[float] | None:
        """Histogram data: realised net returns of the comparable set (for the detail view)."""
        g = self.groups.get((strategy, state))
        if g is None: return None
        hi = HORIZONS.index(H)
        rows = np.arange(g.n)
        if x is not None and g.n >= 40:
            q = np.nan_to_num((np.array([x.get(c, np.nan) for c in g.feat_cols], float) - g.mu) / g.sd, nan=0.0)
            rows = np.argsort(((g.X - q) ** 2).sum(1))[: min(self.K, g.n)]
        y = g.Y[rows, hi]
        return [float(v) for v in y[~np.isnan(y)]]
