"""Parallel, incremental, rate-limit-aware Yahoo Finance ingestion with local Parquet caching."""
from __future__ import annotations
import datetime as dt, json, logging, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, yfinance as yf

from ..config import load_config, META_DIR
from . import store, universe
from .validate import clean_ohlcv, validate_symbol, repair_splits, repair_ref_jumps

log = logging.getLogger("screener.fetch")
RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
          "Volume": "volume", "Dividends": "dividends", "Stock Splits": "splits"}
TZ = {"US": ("America/New_York", dt.time(16, 30)), "IN": ("Asia/Kolkata", dt.time(16, 0))}


def _drop_incomplete_today(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Never keep a bar for a session that has not closed yet (partial bar => look-ahead in live signals)."""
    tz, close_t = TZ[market]
    now = dt.datetime.now(ZoneInfo(tz))
    if len(df) and df.index[-1].date() == now.date() and now.time() < close_t:
        return df.iloc[:-1]
    return df


def _normalise(raw: pd.DataFrame) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    df = raw.rename(columns=RENAME)
    for c in store.COLS:
        if c not in df.columns:
            df[c] = 0.0 if c in ("dividends", "splits") else np.nan
    df = df[store.COLS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.dropna(subset=["close"])
    df[["dividends", "splits"]] = df[["dividends", "splits"]].fillna(0.0)
    if len(df):
        df, _ = repair_splits(df)
    return df if len(df) else None


def _download(symbols: list[str], start: str, retries: int, backoff: float) -> dict[str, pd.DataFrame]:
    """Download a batch with exponential backoff; falls back to per-symbol on partial failure."""
    for attempt in range(retries):
        try:
            raw = yf.download(symbols, start=start, auto_adjust=False, actions=True, group_by="ticker",
                              progress=False, threads=False, timeout=30)
            out = {}
            for s in symbols:
                try:
                    sub = raw[s] if len(symbols) > 1 else raw
                    d = _normalise(sub.dropna(how="all"))
                    if d is not None:
                        out[s] = d
                except KeyError:
                    pass
            if out or attempt == retries - 1:
                return out
        except Exception as e:  # rate limit / network
            log.warning("batch failed (%s) attempt %d: %s", symbols[:2], attempt + 1, str(e)[:120])
        time.sleep(backoff * (2 ** attempt))
    return {}


def _merge_incremental(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame | None, bool]:
    """Append `new` to `old`. Returns (merged, needs_full_refetch).
    Yahoo back-adjusts history on splits/dividends, so a mismatch on overlapping rows => refetch everything."""
    ov = old.index.intersection(new.index)
    if len(ov):
        a = (old.loc[ov, "adj_close"] / old.loc[ov, "close"]).to_numpy()
        b = (new.loc[ov, "adj_close"] / new.loc[ov, "close"]).to_numpy()
        c_old, c_new = old.loc[ov, "close"].to_numpy(), new.loc[ov, "close"].to_numpy()
        if np.nanmax(np.abs(b / a - 1)) > 2e-4 or np.nanmax(np.abs(c_new / c_old - 1)) > 2e-4:
            return None, True
    merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    return merged, False


def update_symbols(market: str, symbols: list[str], cfg: dict | None = None, full: bool = False,
                   ref: bool = False) -> dict:
    """Fetch/refresh price history for symbols. Parallel over batches; incremental when cached."""
    cfg = cfg or load_config()
    dcfg = cfg["data"]
    hist_start = cfg["history_start"]
    last = {} if full else store.last_dates(market) if not ref else {s: d for s, d in store.last_dates(market).items()}
    todo_full, todo_inc = [], []
    for s in symbols:
        (todo_inc if s in last else todo_full).append(s)
    report = {"ok": 0, "failed": [], "refetched": 0, "updated_rows": 0}
    cal_start = {s: (last[s] - pd.Timedelta(days=10)).strftime("%Y-%m-%d") for s in todo_inc}

    def job(batch: list[str], start: str, incremental: bool):
        ref_set = ref
        res = _download(batch, start, dcfg["max_retries"], dcfg["backoff_s"])
        out = {"ok": 0, "failed": [], "refetch": [], "rows": 0}
        for s in batch:
            new = res.get(s)
            if new is None:
                if incremental:   # no new rows is fine (e.g. holiday); only flag if nothing cached
                    out["ok"] += 1
                else:
                    out["failed"].append(s)
                continue
            new = _drop_incomplete_today(new, market) if market in TZ else new
            if ref_set and len(new) > 1:
                new, _ = repair_ref_jumps(new)
            if incremental:
                old = store.read_symbol(market, s)
                merged, refetch = _merge_incremental(old, new) if len(new) else (old, False)
                if new["splits"].iloc[-3:].abs().sum() > 0 or (new.index > old.index[-1]).any() and \
                        new.loc[new.index > old.index[-1], "dividends"].abs().sum() > 0:
                    refetch = True     # new corporate action => history is re-based by Yahoo
                if refetch:
                    out["refetch"].append(s)
                    continue
                out["rows"] += max(0, len(merged) - len(old))
                store.write_symbol(market, s, merged)
            else:
                store.write_symbol(market, s, new)
                out["rows"] += len(new)
            out["ok"] += 1
        return out

    def run(groups):
        bs = dcfg["batch_size"]
        jobs = []
        with ThreadPoolExecutor(max_workers=dcfg["workers"]) as ex:
            for syms, start_of, inc in groups:
                for i in range(0, len(syms), bs):
                    b = syms[i:i + bs]
                    # incremental batch start = min of members' start
                    st = min(start_of(x) for x in b)
                    jobs.append(ex.submit(job, b, st, inc))
            outs = []
            for f in as_completed(jobs):
                outs.append(f.result())
        return outs

    outs = run([(todo_full, lambda s: hist_start, False), (todo_inc, lambda s: cal_start[s], True)])
    refetch = [s for o in outs for s in o["refetch"]]
    if refetch:
        report["refetched"] = len(refetch)
        outs += run([(refetch, lambda s: hist_start, False)])
    for o in outs:
        report["ok"] += o["ok"]; report["failed"] += o["failed"]; report["updated_rows"] += o["rows"]
    return report


def fetch_fundamentals(market: str, uni: pd.DataFrame, cfg: dict, force: bool = False) -> pd.DataFrame:
    """Shares outstanding / market cap via fast_info (cached with TTL)."""
    ttl = pd.Timedelta(days=cfg["data"]["fundamentals_ttl_days"])
    for c in ("shares", "mcap", "price", "fund_updated"):
        if c not in uni.columns:
            uni[c] = np.nan if c != "fund_updated" else pd.NaT
    uni["fund_updated"] = pd.to_datetime(uni["fund_updated"])
    now = pd.Timestamp.now().normalize()
    stale = uni.index[(uni["fund_updated"].isna()) | (now - uni["fund_updated"] > ttl) | (uni["shares"].isna())] if not force else uni.index

    def one(i):
        s = uni.at[i, "symbol"]
        for k in range(3):
            try:
                fi = yf.Ticker(s).fast_info
                sh, mc, px = fi.get("shares"), fi.get("marketCap"), fi.get("lastPrice")
                return i, sh, mc, px
            except Exception:
                time.sleep(1.5 * (k + 1))
        return i, None, None, None

    with ThreadPoolExecutor(max_workers=cfg["data"]["workers"] * 2) as ex:
        for i, sh, mc, px in ex.map(one, stale):
            if sh: uni.at[i, "shares"] = float(sh)
            if mc: uni.at[i, "mcap"] = float(mc)
            if px: uni.at[i, "price"] = float(px)
            uni.at[i, "fund_updated"] = now
    return uni


def update_market(market: str, cfg: dict | None = None, full: bool = False, limit: int | None = None,
                  refresh_universe: bool = True) -> dict:
    """End-to-end: universe -> prices -> benchmark/sector refs -> fundamentals -> validation report."""
    cfg = cfg or load_config()
    mc = cfg["markets"][market]
    META_DIR.mkdir(parents=True, exist_ok=True)
    up = universe.universe_path(market)
    if refresh_universe or not up.exists():
        uni = universe.load_universe(market, mc)
        if up.exists():   # keep cached fundamentals
            old = pd.read_parquet(up)
            keep = [c for c in ("shares", "mcap", "price", "fund_updated") if c in old.columns]
            uni = uni.merge(old[["symbol"] + keep], on="symbol", how="left")
    else:
        uni = pd.read_parquet(up)
    if limit:
        uni = uni.iloc[:limit].copy()
    t0 = time.time()
    rep = update_symbols(market, uni.symbol.tolist(), cfg, full=full)
    refs = [mc["benchmark"], mc["benchmark_index"]] + list(mc.get("sector_etfs", {}).values())
    ref_rep = update_symbols(market, refs, cfg, full=full, ref=True)
    uni = fetch_fundamentals(market, uni, cfg)
    have = set(store.last_dates(market))
    uni = uni[uni.symbol.isin(have)].reset_index(drop=True)
    uni.to_parquet(up)
    # validation + cleaning pass
    cal = store.read_symbol(market, mc["benchmark"]).index
    vrep = {}
    for s in uni.symbol:
        df = store.read_symbol(market, s)
        cleaned, iss = clean_ohlcv(df)
        v = validate_symbol(cleaned.dropna(subset=["close"]), cal)
        v.update(iss)
        vrep[s] = v
    (META_DIR / f"{market}_validation.json").write_text(json.dumps(vrep))
    summary = {"market": market, "symbols": len(uni), "fetch": {**rep, "failed": rep["failed"][:50]},
               "refs": ref_rep["ok"], "seconds": round(time.time() - t0, 1),
               "with_shares": int(uni.shares.notna().sum()),
               "updated_at": dt.datetime.now().isoformat(timespec="seconds")}
    (META_DIR / f"{market}_update.json").write_text(json.dumps(summary, indent=1))
    return summary
