"""Parquet storage (one file per symbol) + DuckDB query layer."""
from __future__ import annotations
from pathlib import Path
import duckdb, pandas as pd
from ..config import RAW_DIR, DATA_DIR

COLS = ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]


def _fname(symbol: str) -> str:
    return symbol.replace("^", "_IDX_").replace("/", "_") + ".parquet"


def market_dir(market: str) -> Path:
    d = RAW_DIR / market
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_for(market: str, symbol: str) -> Path:
    return market_dir(market) / _fname(symbol)


def read_symbol(market: str, symbol: str) -> pd.DataFrame | None:
    p = path_for(market, symbol)
    if not p.exists():
        return None
    return pd.read_parquet(p)


def write_symbol(market: str, symbol: str, df: pd.DataFrame) -> None:
    df = df[COLS].astype("float64").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index.name = "date"
    df.to_parquet(path_for(market, symbol), compression="zstd")


def last_dates(market: str) -> dict[str, pd.Timestamp]:
    """Last stored date per symbol (via DuckDB, one pass over all files)."""
    d = market_dir(market)
    files = list(d.glob("*.parquet"))
    if not files:
        return {}
    con = duckdb.connect()
    rows = con.execute(f"SELECT filename, max(date) FROM read_parquet('{d}/*.parquet', filename=true) GROUP BY filename").fetchall()
    out = {}
    for fn, mx in rows:
        name = Path(fn).name[:-8].replace("_IDX_", "^")
        out[name] = pd.Timestamp(mx)
    return out


def load_frames(market: str, symbols: list[str], start: str | None = None, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Load OHLCV for symbols using DuckDB (fast multi-file scan). Returns {field: dates x symbols}."""
    d = market_dir(market)
    files = [str(path_for(market, s)) for s in symbols if path_for(market, s).exists()]
    if not files:
        raise FileNotFoundError(f"no data for {market}")
    con = duckdb.connect()
    where = []
    if start: where.append(f"date >= DATE '{start}'")
    if end: where.append(f"date <= DATE '{end}'")
    w = ("WHERE " + " AND ".join(where)) if where else ""
    flist = ",".join(f"'{f}'" for f in files)
    df = con.execute(f"SELECT filename, date, {','.join(COLS)} FROM read_parquet([{flist}], filename=true) {w}").df()
    df["symbol"] = df["filename"].map(lambda f: Path(f).name[:-8].replace("_IDX_", "^"))
    df["date"] = pd.to_datetime(df["date"])
    out = {}
    for c in COLS:
        out[c] = df.pivot(index="date", columns="symbol", values=c).sort_index()
    return out
