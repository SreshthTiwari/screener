"""Universe construction from public index-constituent lists.

LIMITATION (disclosed in UI + docs): lists are *current* constituents. Yahoo Finance does not provide
point-in-time membership or delisted securities, so backtests carry survivorship bias. The pipeline supports
an optional membership table (data/meta/{market}_membership.csv with symbol,start,end) that, if supplied,
is honoured as a point-in-time mask in the backtester.
"""
from __future__ import annotations
import io, re
import pandas as pd, requests
from ..config import META_DIR

UA = {"User-Agent": "Mozilla/5.0 (screener research client)"}
WIKI = {"sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"}
NIFTY500 = ["https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
            "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"]


def _get(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return r.text


def yahoo_us(sym: str) -> str:
    return sym.strip().upper().replace(".", "-")


def load_us(lists=("sp500", "sp400", "sp600")) -> pd.DataFrame:
    frames = []
    for key in lists:
        tables = pd.read_html(io.StringIO(_get(WIKI[key])))
        t = next(x for x in tables if "Symbol" in x.columns and any("GICS" in str(c) and "Sector" in str(c) for c in x.columns))
        sec = next(c for c in t.columns if "GICS" in str(c) and "Sector" in str(c))
        sub = next((c for c in t.columns if "Sub" in str(c)), sec)
        name = "Security" if "Security" in t.columns else t.columns[1]
        frames.append(pd.DataFrame({"symbol": t["Symbol"].map(yahoo_us), "name": t[name], "sector": t[sec],
                                    "industry": t[sub], "source": key}))
    df = pd.concat(frames).drop_duplicates("symbol").reset_index(drop=True)
    return df[df.symbol.str.match(r"^[A-Z0-9\-]+$")]


def load_in() -> pd.DataFrame:
    last = None
    for url in NIFTY500:
        try:
            df = pd.read_csv(io.StringIO(_get(url)))
            break
        except Exception as e:  # try next mirror
            last = e
    else:
        raise RuntimeError(f"Nifty500 list unavailable: {last}")
    df = df[df["Series"].eq("EQ")] if "Series" in df.columns else df
    return pd.DataFrame({"symbol": df["Symbol"].str.strip().str.upper() + ".NS",
                         "name": df["Company Name"], "sector": df["Industry"], "industry": df["Industry"],
                         "source": "nifty500"}).drop_duplicates("symbol").reset_index(drop=True)


def load_universe(market: str, cfg: dict) -> pd.DataFrame:
    return load_us(tuple(cfg["universe"])) if market == "US" else load_in()


def universe_path(market: str):
    return META_DIR / f"{market}_universe.parquet"


def read_universe(market: str) -> pd.DataFrame:
    p = universe_path(market)
    if not p.exists():
        raise FileNotFoundError(f"No universe for {market}; run `python -m screener.cli update --market {market}`")
    return pd.read_parquet(p)
