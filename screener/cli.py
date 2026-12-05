"""Command line entry points:  python -m screener.cli <command> [options]   (see README for reproducible runs)"""
from __future__ import annotations
import argparse, json, logging


def main():
    ap = argparse.ArgumentParser(prog="screener")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update", help="fetch/refresh market data (incremental)")
    u.add_argument("--market", default="ALL"); u.add_argument("--full", action="store_true"); u.add_argument("--limit", type=int)
    b = sub.add_parser("backtest", help="signals -> events -> backtests for all strategies, exits, horizons")
    b.add_argument("--market", default="ALL")
    o = sub.add_parser("optimize", help="walk-forward parameter optimisation")
    o.add_argument("--market", default="ALL"); o.add_argument("--strategies", nargs="*"); o.add_argument("--n-random", type=int)
    o.add_argument("--method", choices=["random", "grid"])
    m = sub.add_parser("model", help="evaluate estimators / LightGBM on the untouched test period")
    m.add_argument("--market", default="ALL")
    s = sub.add_parser("serve", help="start API + dashboard")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    mk = lambda x: ["US", "IN"] if x.market == "ALL" else [x.market]
    if a.cmd == "update":
        from .data.fetch import update_market
        for m_ in mk(a):
            print(json.dumps(update_market(m_, full=a.full, limit=a.limit), indent=1))
    elif a.cmd == "backtest":
        from .backtest.runner import run_backtest
        for m_ in mk(a): run_backtest(m_)
    elif a.cmd == "optimize":
        from .config import load_config
        from .optimize.search import run_optimization
        cfg = load_config({"optimize": {"method": a.method}} if a.method else None)
        for m_ in mk(a): run_optimization(m_, a.strategies, cfg, a.n_random)
    elif a.cmd == "model":
        from .predict.model import evaluate
        for m_ in mk(a): evaluate(m_)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("screener.api.app:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
