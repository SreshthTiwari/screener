"""Parameter optimisation with chronological walk-forward validation and an untouched final test set.

Protocol
  1. Dev window = first (1 - test_fraction) of the history; TEST window is never read until the very end.
  2. Candidates = signal-parameter samples (random or grid over spec["param_space"]) x holding period x exit rule.
     The default configuration x all (H, exit) is always included as the reference.
  3. Rolling folds: train [a,b) | embargo | validation [b+embargo, c). Trades whose exit falls beyond the dev end
     are purged, so no label overlaps the test set; the embargo (>= longest horizon) separates train from validation.
  4. Objective = annualised NET return on deployed capital in a window (portfolio sim incl. costs/taxes), subject to
     min trades and max drawdown. Per-fold selection on TRAIN -> score on VALIDATION = honest walk-forward estimate.
  5. Final pick maximises mean(val) - lambda*std(val), blended with a smooth additive (ridge) surrogate so isolated
     narrow peaks lose to broad plateaus. Parameter sensitivity + stability are reported.
  6. The chosen config (and the default) are evaluated ONCE on the test window."""
from __future__ import annotations
import itertools, time
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

from ..config import HORIZONS, RESULTS_DIR, load_config
from ..indicators.panel import Panel
from ..strategies import make, SPECS
from ..backtest import events as E, runner
from ..backtest.runner import WARMUP, portfolio_run, evaluate_set, baseline_events

OPT_STATE = {"momentum": "QUALIFIED", "vcp": "BREAKOUT", "pullback": "CONFIRMED", "sector": "QUALIFIED", "meanrev": "CONFIRMED"}
EXITS = {"fixed": {}, "atr_2_4": {"stop": ("atr", 2.0), "target": ("atr", 4.0)}, "atr_2": {"stop": ("atr", 2.0)},
         "atr_3_6": {"stop": ("atr", 3.0), "target": ("atr", 6.0)}, "trail_2": {"stop": ("atr", 2.0), "trail_atr": 2.0},
         "trail_3": {"stop": ("atr", 3.0), "trail_atr": 3.0}, "pct_5_10": {"stop": ("pct", 0.05), "target": ("pct", 0.10)},
         "pct_8_15": {"stop": ("pct", 0.08), "target": ("pct", 0.15)}, "pct_10_20": {"stop": ("pct", 0.10), "target": ("pct", 0.20)},
         "struct": {"stop": ("struct", 0), "target": ("struct", 0)}, "struct_stop": {"stop": ("struct", 0)}}


def obj_window(dr, expo, acc, e_idx, a, b, min_trades):
    d, x = dr[a:b], expo[a:b]
    n = int(((e_idx >= a) & (e_idx < b) & acc).sum())
    if len(d) < 20 or x.mean() <= 1e-6:
        return {"obj": np.nan, "n": n, "dd": np.nan, "ok": False}
    eq = np.cumprod(1 + d)
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"obj": float(d.mean() * 252 / x.mean()), "n": n, "dd": dd, "ok": n >= min_trades}


def make_folds(lo, split, cfg):
    o = cfg["optimize"]
    tr, va, st, em = int(o["train_years"] * 252), int(o["val_years"] * 252), int(o["step_years"] * 252), o["embargo_days"]
    folds, a = [], lo
    while a + tr + em + va <= split:
        folds.append((a, a + tr, a + tr + em, a + tr + em + va))
        a += st
    return folds


def optimize_strategy(p: Panel, sid: str, cfg: dict, state: str | None = None, n_random: int | None = None,
                      log=print, seed: int = 11) -> dict:
    t0 = time.time()
    o = cfg["optimize"]
    mcfg = cfg["markets"][p.market]
    state = state or OPT_STATE[sid]
    spec = SPECS[sid]
    names = [s["name"] for s in spec["states"]]
    k = names.index(state) + 1
    lo, hi = WARMUP, p.T - 1
    split = lo + int((1 - o["test_fraction"]) * (hi - lo))
    folds = make_folds(lo, split, cfg)
    elig = p.eligibility(mcfg["eligibility"])
    arrays = {"o": p.np(p.open), "h": p.np(p.high), "l": p.np(p.low), "c": p.np(p.close)}
    strat = make(sid)
    space = spec["param_space"]
    rng = np.random.default_rng(seed)
    default = {kk: spec["params"][kk] for kk in space}
    if o["method"] == "grid":
        keys = list(space)
        sig_list = [dict(zip(keys, v)) for v in itertools.product(*[space[kk] for kk in keys])]
    else:
        n = n_random or o["n_random"]
        sig_list = [{kk: space[kk][rng.integers(len(space[kk]))] for kk in space} for _ in range(n)]
    all_combos = [(H, e) for H in HORIZONS for e in EXITS]
    trials = []

    def run_signal(sp, combos, tag):
        strat.params = {**spec["params"], **sp}
        codes = strat.evaluate(p, elig).to_numpy()
        lv = spec["levels"]
        ev = E.make_events(p, codes == k, sid, state, p.get(lv["stop"]) if lv.get("stop") else None,
                           p.get(lv["target"]) if lv.get("target") else None, cfg["backtest"]["cooldown_days"], lo, split - 1)
        if len(ev) == 0:
            return
        for H, en in combos:
            rule = EXITS[en]
            out = E.run_outcomes(p, ev, H, rule, mcfg, arrays)
            keep = (out["xi"] >= 0) & (out["xi"] < split)               # purge labels that reach into the test set
            evk, ok = ev[keep], out[keep]
            if len(evk) < 5:
                continue
            dr, expo, acc = portfolio_run(p, evk, ok, rule, cfg, arrays, 0, split - 1)
            e_idx = evk["ti"].to_numpy() + 1
            tr_, va_ = [], []
            for (a, b, c0, c1) in folds:
                tr_.append(obj_window(dr, expo, acc, e_idx, a, b, o["min_trades"]))
                va_.append(obj_window(dr, expo, acc, e_idx, c0, c1, max(10, o["min_trades"] // 3)))
            full = obj_window(dr, expo, acc, e_idx, lo, split, o["min_trades"])
            trials.append({"tag": tag, "sig": sp, "H": H, "exit": en, "tr": tr_, "va": va_, "full": full,
                           "mean_net": float(ok["net"].mean())})

    run_signal(default, all_combos, "default")
    for i, sp in enumerate(sig_list):
        sub = [all_combos[j] for j in rng.choice(len(all_combos), size=8, replace=False)]
        run_signal(sp, sub, "search")
        if (i + 1) % 20 == 0:
            log(f"  [{p.market}/{sid}] {i+1}/{len(sig_list)} signal configs, {len(trials)} trials, {time.time()-t0:.0f}s")
    if not trials:
        return {"strategy": sid, "state": state, "error": "no trials produced signals"}

    # ----- scoring
    def fold_arr(t, key): return np.array([w["obj"] for w in t[key]], float)
    def ok_arr(t, key): return np.array([w["ok"] for w in t[key]], bool)
    dd_lim = o["max_drawdown"]
    rows = []
    for i, t in enumerate(trials):
        va, vo = fold_arr(t, "va"), ok_arr(t, "va")
        vaf = np.where(vo, va, np.nan)
        n_valid = int(np.isfinite(vaf).sum())
        mean, sd = (np.nanmean(vaf), np.nanstd(vaf)) if n_valid >= max(2, len(folds) // 2) else (np.nan, np.nan)
        dd = np.nanmin([w["dd"] for w in t["va"]] or [np.nan]) if n_valid else np.nan
        feasible = n_valid >= max(2, len(folds) // 2) and (np.isnan(dd) or dd >= -dd_lim)
        rows.append({"i": i, "val_mean": mean, "val_std": sd, "val_dd": dd, "robust": mean - o["stability_lambda"] * sd if feasible else np.nan,
                     "feasible": bool(feasible), "val_trades": int(sum(w["n"] for w in t["va"]))})
    sc = pd.DataFrame(rows)
    feat = pd.DataFrame([{**t["sig"], "H": t["H"], "exit": t["exit"]} for t in trials]).astype(str)
    X = pd.get_dummies(feat)
    ok = sc["feasible"].to_numpy()
    sur = np.full(len(sc), np.nan)
    if ok.sum() >= 10:
        r = Ridge(alpha=3.0).fit(X[ok], sc.loc[ok, "robust"])
        sur = r.predict(X)
    sc["surrogate"] = sur
    sc["smooth"] = np.where(ok, 0.5 * sc["robust"] + 0.5 * np.nan_to_num(sc["surrogate"], nan=0), np.nan)
    best_i = int(sc["smooth"].idxmax()) if ok.any() else None

    # ----- honest walk-forward: select on train per fold, score on following validation
    wf = []
    for f, (a, b, c0, c1) in enumerate(folds):
        tr = np.array([t["tr"][f]["obj"] if t["tr"][f]["ok"] else np.nan for t in trials])
        if np.isfinite(tr).any():
            j = int(np.nanargmax(tr))
            d = [i for i, t in enumerate(trials) if t["tag"] == "default"]
            dv = [trials[i]["va"][f]["obj"] for i in d if trials[i]["H"] == trials[j]["H"] and trials[i]["exit"] == trials[j]["exit"]]
            wf.append({"fold": f, "train": [str(p.dates[a].date()), str(p.dates[b - 1].date())],
                       "val": [str(p.dates[c0].date()), str(p.dates[c1 - 1].date())], "selected_H": trials[j]["H"],
                       "selected_exit": trials[j]["exit"], "selected_sig": trials[j]["sig"], "train_obj": float(tr[j]),
                       "val_obj": trials[j]["va"][f]["obj"], "val_n": trials[j]["va"][f]["n"],
                       "default_same_exit_val_obj": dv[0] if dv else None})
    # ----- sensitivity (marginal mean robust score per param value) and heatmap
    f2 = feat.copy(); f2["robust"] = sc["robust"].to_numpy(); f2 = f2[ok]
    sens = {}
    for c in feat.columns:
        g = f2.groupby(c)["robust"].agg(["mean", "count"]).reset_index()
        sens[c] = [{"value": str(r[c]), "mean": float(r["mean"]), "n": int(r["count"])} for _, r in g.iterrows()]
    spread = {c: float(np.nanstd([x["mean"] for x in v])) for c, v in sens.items() if len(v) > 1}
    top2 = sorted(spread, key=spread.get, reverse=True)[:2]
    heat = None
    if len(top2) == 2:
        pv = f2.pivot_table(index=top2[0], columns=top2[1], values="robust", aggfunc="mean")
        heat = {"x": top2[1], "y": top2[0], "xs": [str(c) for c in pv.columns], "ys": [str(i) for i in pv.index],
                "z": [[None if pd.isna(v) else float(v) for v in row] for row in pv.to_numpy()]}
    res = {"market": p.market, "strategy": sid, "state": state, "n_trials": len(trials), "n_feasible": int(ok.sum()),
           "folds": [[str(p.dates[x].date()) for x in (f[0], f[1] - 1, f[2], f[3] - 1)] for f in folds],
           "dev_end": str(p.dates[split - 1].date()), "test_start": str(p.dates[split].date()), "walk_forward": wf,
           "wf_mean_val": float(np.nanmean([w["val_obj"] for w in wf])) if wf else None,
           "sensitivity": sens, "param_spread": spread, "heatmap": heat, "seconds": round(time.time() - t0, 1)}
    # default reference = best-by-robust among default-signal trials
    dsc = sc[[t["tag"] == "default" for t in trials]]
    dsc = dsc[dsc.feasible]
    def desc(i):
        t, r = trials[i], sc.loc[i]
        return {"sig": t["sig"], "H": t["H"], "exit": t["exit"], "val_mean": r.val_mean, "val_std": r.val_std, "val_dd": r.val_dd,
                "robust": r.robust, "smooth": r.smooth, "val_trades": r.val_trades,
                "val_by_fold": [w["obj"] for w in t["va"]]}
    res["default_best"] = desc(int(dsc["robust"].idxmax())) if len(dsc) else None
    res["top_trials"] = [desc(int(i)) for i in sc[ok].sort_values("smooth", ascending=False).head(10)["i"]]
    if best_i is not None:
        res["best"] = desc(best_i)
        pct = float((sc.loc[ok, "robust"] <= sc.loc[best_i, "robust"]).mean())
        near = sc.loc[ok, "robust"] >= 0.8 * sc.loc[best_i, "robust"]
        res["stability"] = {"robust_percentile": pct, "plateau_fraction": float(near.mean()),
                            "note": "plateau_fraction = share of feasible trials within 80% of the chosen robust score; higher = broader optimum"}
        # ----- FINAL TEST (single evaluation)
        bt = trials[best_i]
        res["test"] = final_test(p, sid, state, spec, k, bt, trials[[i for i, t in enumerate(trials) if t["tag"] == "default"][0]] if False else None,
                                 cfg, elig, arrays, split, hi, strat, default, res.get("default_best"))
    return res


def final_test(p, sid, state, spec, k, bt, _unused, cfg, elig, arrays, split, hi, strat, default, default_best):
    mcfg = cfg["markets"][p.market]
    out = {}
    def run(sp, H, en):
        strat.params = {**spec["params"], **sp}
        codes = strat.evaluate(p, elig).to_numpy()
        lv = spec["levels"]
        ev = E.make_events(p, codes == k, sid, state, p.get(lv["stop"]) if lv.get("stop") else None,
                           p.get(lv["target"]) if lv.get("target") else None, cfg["backtest"]["cooldown_days"], split, hi)
        if len(ev) == 0:
            return {"n_signals": 0}, ev
        return evaluate_set(p, ev, EXITS[en], H, cfg, arrays, split, hi), ev
    out["optimized"], ev_opt = run(bt["sig"], bt["H"], bt["exit"])
    out["optimized_config"] = {"sig": bt["sig"], "H": bt["H"], "exit": bt["exit"]}
    if default_best:
        out["default"], _ = run(default_best["sig"], default_best["H"], default_best["exit"])
        out["default_config"] = {"sig": default_best["sig"], "H": default_best["H"], "exit": default_best["exit"]}
    if len(ev_opt):
        rb = baseline_events(p, cfg, elig, lo=split, hi=hi, rand_like=ev_opt, with_horizons=False)
        rb = rb[rb.strategy.str.startswith("random|")]
        if len(rb):
            out["random_same_dates"] = evaluate_set(p, rb, EXITS[bt["exit"]], bt["H"], cfg, arrays, split, hi)
    mc = runner.benchmark_stats(p, split, hi, mcfg)
    out["benchmark"] = {k_: v for k_, v in mc.items() if k_ != "curves"}
    for kk in ("optimized", "default", "random_same_dates"):
        if kk in out:
            out[kk].pop("curves", None)
    return out


def run_optimization(market: str, strategies=None, cfg=None, n_random=None, log=print, panel=None):
    cfg = cfg or load_config()
    p = panel or Panel.load(market, cfg)
    res = {}
    for sid in strategies or list(SPECS):
        r = optimize_strategy(p, sid, cfg, n_random=n_random, log=log)
        res[sid] = r
        log(f"[{market}] {sid}: trials={r.get('n_trials')} feasible={r.get('n_feasible')} {r.get('seconds')}s")
    d = RESULTS_DIR / market
    d.mkdir(parents=True, exist_ok=True)
    runner.jdump({"generated": pd.Timestamp.now().isoformat(timespec="seconds"), "method": cfg["optimize"]["method"],
                  "n_random": n_random or cfg["optimize"]["n_random"], "results": res}, d / "optimization.json")
    return res
