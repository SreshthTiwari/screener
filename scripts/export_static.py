"""Export every API response the dashboard needs as static JSON (for GitHub Pages).

    PYTHONPATH=. python scripts/export_static.py [--out frontend/public/data]

Produces data/meta.json and, per market: screen, sectors, monthly, backtest, optimization, model,
curves/<key>.json and stock/<symbol>.json (every stock that has a signal row or a monthly pick)."""
from __future__ import annotations
import argparse, json, re, shutil, time
from pathlib import Path
from screener.api.service import SVC
from screener.backtest.runner import _clean


def safe(s: str) -> str:            # must match safeName() in frontend/src/api.ts
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def rnd(o, nd=5):
    if isinstance(o, dict): return {k: rnd(v, nd) for k, v in o.items()}
    if isinstance(o, list): return [rnd(v, nd) for v in o]
    if isinstance(o, float): return round(o, nd)
    return o


def dump(obj, path: Path, nd=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rnd(_clean(obj), nd), separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frontend/public/data")
    out = Path(ap.parse_args().out)
    if out.exists(): shutil.rmtree(out)
    t0 = time.time()
    meta = SVC.meta()
    meta["static"] = {"exported": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    dump(meta, out / "meta.json")
    for m in ("US", "IN"):
        d = out / m
        scr = SVC.screen(m, {})
        dump(scr, d / "screen.json")
        dump(SVC.sectors(m), d / "sectors.json")
        mon = SVC.monthly(m)
        dump(mon, d / "monthly.json")
        for name, f in (("backtest", "backtest.json"), ("optimization", "optimization.json"), ("model", "model_report.json")):
            j = SVC.read_json(m, f)
            if j is not None: dump(j, d / f"{name}.json")
        cv = SVC.read_json(m, "curves.json")
        if cv:
            for key, variants in cv["sets"].items():
                dump({"benchmark": cv["benchmark"], "variants": variants}, d / "curves" / f"{safe(key)}.json", 4)
        syms = {r["symbol"] for r in scr["rows"]} | {p["symbol"] for x in mon["months"] for p in x["picks"]}
        for s in sorted(syms):
            dump(SVC.detail(m, s, {}), d / "stock" / f"{safe(s)}.json", 4)
        print(m, "stocks", len(syms), f"{time.time() - t0:.0f}s", flush=True)
    tot = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"exported {tot / 1e6:.1f} MB to {out}")


if __name__ == "__main__":
    main()
