"""Out-of-sample comparison of estimators; optional LightGBM model retained only if it clearly beats baselines.

Split: chronological. Train = events with signal date < holdout start - embargo (labels purged), Test = events at or
after holdout start (the same final untouched period as the optimizer). Compared on the test set:
  baseline_group : strategy/state mean (what a plain 'historical average of comparable setups' says)
  shrunk_knn     : the Estimator (shrinkage + nearest comparable setups)
  lightgbm       : gradient-boosted trees on technical features
Metrics: RMSE, Spearman IC with realised return, and realised mean of the top quintile of predictions."""
from __future__ import annotations
import pickle, time, warnings
warnings.filterwarnings('ignore', category=Warning, module='lightgbm')
import numpy as np, pandas as pd
from scipy.stats import spearmanr

from ..config import HORIZONS, RESULTS_DIR, load_config
from ..backtest.events import FEATURE_NAMES
from ..backtest.runner import jdump, WARMUP
from .estimator import Estimator

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None


def design(ev: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    X = ev[FEATURE_NAMES].copy()
    ss = ev["strategy"] + "/" + ev["state"]
    for k in keys:
        X["g_" + k] = (ss == k).astype(np.float32)
    return X


def metrics(y, pred, top=0.2):
    ok = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    if len(y) < 30:
        return {"n": int(len(y))}
    ic = spearmanr(pred, y)[0]
    q = pred >= np.quantile(pred, 1 - top)
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((y - pred) ** 2))), "ic": float(ic),
            "top_quintile_realised": float(y[q].mean()), "all_realised": float(y.mean())}


def evaluate(market: str, cfg: dict | None = None, log=print) -> dict:
    cfg = cfg or load_config()
    d = RESULTS_DIR / market
    ev = pd.read_parquet(d / "events.parquet")
    ev = ev[~ev.strategy.str.startswith(("random|", "base_"))].reset_index(drop=True)
    dates = np.sort(ev["date"].unique())
    cut = pd.Timestamp(dates[int(len(dates) * (1 - cfg["optimize"]["test_fraction"]))])
    emb = pd.Timedelta(days=int(cfg["optimize"]["embargo_days"] * 1.5))
    tr = ev[ev.date < cut - emb]
    te = ev[ev.date >= cut]
    full_ev = pd.read_parquet(d / "events.parquet")
    est_tr = Estimator(full_ev[full_ev.date < cut - emb])
    est_g = Estimator(full_ev[full_ev.date < cut - emb], use_knn=False)
    keys = sorted((tr.strategy + "/" + tr.state).unique())
    report = {"market": market, "holdout_start": str(cut.date()), "n_train": int(len(tr)), "n_test": int(len(te)), "by_h": {}}
    Xtr, Xte = design(tr, keys), design(te, keys)
    gain = {"ic": [], "rmse": []}
    models = {}
    for H in HORIZONS:
        col = f"net_{H}"
        ytr_all = tr[col].to_numpy(float); yte = te[col].to_numpy(float)
        # baselines
        pg = np.full(len(te), np.nan); pk = np.full(len(te), np.nan)
        for (s, st), idx in te.groupby(["strategy", "state"]).groups.items():
            pos = te.index.get_indexer(idx)
            e0 = est_g.estimate(s, st, None)
            if e0 and H in e0["by_h"]:
                pg[pos] = e0["by_h"][H]["mean"]
            if (s, st) in est_tr.groups:
                for r in pos:
                    e1 = est_tr.estimate(s, st, te.iloc[r][FEATURE_NAMES].to_dict())
                    if e1 and H in e1["by_h"]:
                        pk[r] = e1["by_h"][H]["mean"]
        m_ok = np.isfinite(ytr_all)
        res = {"baseline_group": metrics(yte, pg), "shrunk_knn": metrics(yte, pk)}
        if lgb is not None and m_ok.sum() > 500:
            y = np.clip(ytr_all[m_ok], -0.5, 1.0)
            Xm = Xtr[m_ok]
            n_val = int(0.15 * len(Xm))                     # chronological validation tail for early stopping (events sorted by strategy; sort by date)
            order = np.argsort(tr["date"].to_numpy()[m_ok])
            Xm, y = Xm.iloc[order], y[order]
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                  subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)
            m.fit(Xm.iloc[:-n_val], y[:-n_val], eval_set=[(Xm.iloc[-n_val:], y[-n_val:])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
            pl = m.predict(Xte)
            res["lightgbm"] = metrics(yte, pl)
            res["lightgbm"]["best_iter"] = int(m.best_iteration_ or 400)
            models[H] = m.best_iteration_ or 400
            base = res["shrunk_knn"] if res["shrunk_knn"].get("rmse") else res["baseline_group"]
            if base.get("rmse") and res["lightgbm"].get("rmse"):
                gain["rmse"].append(1 - res["lightgbm"]["rmse"] / base["rmse"])
                gain["ic"].append(res["lightgbm"]["ic"] - base["ic"])
        report["by_h"][H] = res
        log(f"[{market}] H={H}: " + " | ".join(f"{k} ic={v.get('ic', float('nan')):.3f} rmse={v.get('rmse', float('nan')):.4f}" for k, v in res.items()))
    mg = cfg["model"]
    ic_gain = float(np.mean(gain["ic"])) if gain["ic"] else None
    rmse_gain = float(np.mean(gain["rmse"])) if gain["rmse"] else None
    retain = bool(ic_gain is not None and ic_gain >= mg["min_ic_gain"] and rmse_gain >= mg["min_rmse_gain"])
    knn_ic = np.nanmean([report["by_h"][H]["shrunk_knn"].get("ic", np.nan) for H in HORIZONS])
    grp_ic = np.nanmean([report["by_h"][H]["baseline_group"].get("ic", np.nan) for H in HORIZONS])
    report.update({"lightgbm_ic_gain_vs_best_baseline": ic_gain, "lightgbm_rmse_gain_vs_best_baseline": rmse_gain,
                   "lightgbm_retained": retain, "knn_vs_group_ic": [float(knn_ic), float(grp_ic)],
                   "use_knn": bool(knn_ic > grp_ic),
                   "rule": f"retain only if mean IC gain >= {mg['min_ic_gain']} and mean RMSE gain >= {mg['min_rmse_gain']:.1%} on unseen test data"})
    if retain:   # refit on all data for live use
        allX = design(ev, keys); order = np.argsort(ev["date"].to_numpy())
        fitted = {}
        for H in HORIZONS:
            y = ev[f"net_{H}"].to_numpy(float); ok = np.isfinite(y)
            m = lgb.LGBMRegressor(n_estimators=models[H], learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.7,
                                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1).fit(allX[ok], np.clip(y[ok], -0.5, 1.0))
            fitted[H] = m
        (d / "model.pkl").write_bytes(pickle.dumps({"models": fitted, "keys": keys}))
    elif (d / "model.pkl").exists():
        (d / "model.pkl").unlink()
    jdump(report, d / "model_report.json")
    return report
