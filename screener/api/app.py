"""FastAPI app: JSON API + static dashboard (frontend/dist)."""
from __future__ import annotations
import subprocess, sys, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import ROOT, RESULTS_DIR
from ..backtest.runner import _clean
from .service import SVC

app = FastAPI(title="Swing Screener")


@app.on_event("startup")
def warm():
    """Pre-load panels/estimators in the background so the first page load is fast."""
    def go():
        for m in ("US", "IN"):
            try:
                SVC.screen(m, {})
            except Exception as e:   # data may not be downloaded yet
                print("warm-up skipped", m, e)
    threading.Thread(target=go, daemon=True).start()
DIST = ROOT / "frontend" / "dist"


def J(obj): return JSONResponse(_clean(obj))


class ScreenReq(BaseModel):
    market: str = "US"
    eligibility: dict = {}
    strategies: dict = {}


@app.get("/api/meta")
def meta(): return J(SVC.meta())


@app.post("/api/screen")
def screen(req: ScreenReq):
    if req.market not in ("US", "IN"): raise HTTPException(400, "unknown market")
    return J(SVC.screen(req.market, {"eligibility": req.eligibility, "strategies": req.strategies}))


@app.post("/api/stock/{market}/{symbol}")
def stock(market: str, symbol: str, req: ScreenReq | None = None):
    try:
        ov = {"eligibility": req.eligibility, "strategies": req.strategies} if req else None
        return JSONResponse(SVC.detail(market, symbol, ov))
    except KeyError:
        raise HTTPException(404, f"{symbol} not in {market} panel")


@app.post("/api/monthly/{market}")
def monthly(market: str, req: ScreenReq | None = None, year: int | None = None):
    if market not in ("US", "IN"): raise HTTPException(400, "unknown market")
    ov = {"eligibility": req.eligibility, "strategies": req.strategies} if req else {}
    return JSONResponse(SVC.monthly(market, year, ov))


@app.get("/api/sectors/{market}")
def sectors(market: str): return JSONResponse(SVC.sectors(market))


@app.get("/api/backtest/{market}")
def backtest(market: str):
    d = SVC.read_json(market, "backtest.json")
    if not d: raise HTTPException(404, "run `python -m screener.cli backtest` first")
    return JSONResponse(d)


@app.get("/api/curves/{market}")
def curves(market: str, key: str = Query(...), variant: str = Query(...)):
    d = SVC.read_json(market, "curves.json")
    if not d: raise HTTPException(404, "no curves")
    s = d["sets"].get(key, {}).get(variant)
    return JSONResponse({"benchmark": d["benchmark"], "series": s})


@app.get("/api/optimization/{market}")
def optimization(market: str):
    d = SVC.read_json(market, "optimization.json")
    if not d: raise HTTPException(404, "run `python -m screener.cli optimize` first")
    return JSONResponse(d)


@app.get("/api/model/{market}")
def model(market: str):
    d = SVC.read_json(market, "model_report.json")
    if not d: raise HTTPException(404, "run `python -m screener.cli model` first")
    return JSONResponse(d)


# ------------------------------------------------------------------ background jobs (subprocess => isolated memory)
class JobReq(BaseModel):
    kind: str                  # update | backtest | optimize | model
    market: str = "ALL"
    strategies: list[str] = []
    n_random: int | None = None


@app.post("/api/jobs")
def start_job(req: JobReq):
    if req.kind not in ("update", "backtest", "optimize", "model"): raise HTTPException(400, "bad kind")
    cmd = [sys.executable, "-m", "screener.cli", req.kind, "--market", req.market]
    if req.kind == "optimize":
        if req.strategies: cmd += ["--strategies", *req.strategies]
        if req.n_random: cmd += ["--n-random", str(req.n_random)]
    jid = uuid.uuid4().hex[:8]
    SVC.jobs[jid] = {"id": jid, "kind": req.kind, "market": req.market, "status": "running", "started": time.time(), "log": ""}

    def run():
        pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        SVC.jobs[jid].update(status="done" if pr.returncode == 0 else "failed", log=(pr.stdout + pr.stderr)[-4000:], ended=time.time())
        SVC.reload()
    threading.Thread(target=run, daemon=True).start()
    return SVC.jobs[jid]


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in SVC.jobs: raise HTTPException(404)
    return SVC.jobs[jid]


@app.get("/api/health")
def health(): return {"ok": True}


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if f.is_file() else DIST / "index.html")
