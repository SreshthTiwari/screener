# Quantitative Swing-Trading Screener (US + India)

Finds stocks currently in historically profitable setups and, for each, estimates 1–5 week net returns **from what comparable setups
actually produced**, with confidence intervals, win probability, downside, and a preferred holding period. Five rule-based strategies,
a look-ahead-safe backtester, walk-forward optimiser, shrinkage-based return estimator (optional LightGBM, only kept if it earns its place),
a FastAPI backend and a React/TypeScript dashboard (TradingView Lightweight Charts).

> **Read this first — what the numbers can and cannot tell you**
> * Data = Yahoo Finance. It offers **no point-in-time index membership and no delisted stocks**, so the universe is *today's* S&P 500/400/600 and Nifty 500.
>   Backtests therefore have **survivorship bias (optimistic)**. Market cap uses *current* shares × historical price. Every UI backtest page prints these limitations.
> * All return figures are **estimates of historical conditional outcomes, not guarantees**. On the shipped data most strategies show small or no edge after costs
>   versus buy-and-hold, and the optimiser's "improved" configurations did **not** beat defaults on the untouched test set — the dashboard reports this rather than hiding it.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..      # builds frontend/dist (served by the API)
```
Python ≥ 3.11 (developed on 3.13), Node ≥ 18. No API keys needed. Optional overrides go in `config/user.json` (same shape as `screener/config.py: DEFAULTS`).

## Reproducible run (≈ 10 minutes total)
```bash
python -m screener.cli update --market ALL --full     # universe, 2011→today OHLCV + actions, benchmarks, shares/market cap (~4 min, parallel)
python -m screener.cli backtest --market ALL          # signals→events→{5 exits × 5 horizons × all signal sets}: results/{US,IN}/backtest.json (~1 min)
python -m screener.cli optimize --market ALL --n-random 150   # walk-forward search; final test touched once (~2 min)
python -m screener.cli model --market ALL             # estimator vs LightGBM on the untouched test period
python -m screener.cli serve --port 8000              # dashboard + API at http://127.0.0.1:8000
```
Incremental daily refresh: `python -m screener.cli update` (only new bars are fetched; a split/dividend triggers a full re-fetch of that ticker because Yahoo
re-bases history). Schedule it with cron/launchd, e.g. `30 23 * * 1-5 cd /path && .venv/bin/python -m screener.cli update`. The dashboard can also trigger jobs (`POST /api/jobs`).
Random search uses fixed seeds (`backtest.seed`, optimiser seed 11) so reruns on the same data reproduce.

Tests / benchmarks / UI smoke test:
```bash
python -m pytest -q                   # 84 tests: indicators, look-ahead, execution timing, strategies, integration, API
PYTHONPATH=. python scripts/benchmark.py   # timings → results/benchmark.json
python scripts/ui_smoke.py            # headless browser walk-through (pip install playwright && playwright install chromium)
```

## Architecture
```
screener/
  config.py            all defaults (eligibility, costs, backtest, optimiser) — everything UI-overridable
  data/                universe.py (index lists) · fetch.py (parallel, incremental, retry/backoff, split repair) · store.py (Parquet+DuckDB) · validate.py
  indicators/          core.py (definitions) · kernels.py (numba: pivots, VCP scan, pullback scan, percentiles) · panel.py (Panel + memoised feature registry)
  strategies/          engine.py (config-driven rule/state engine) · specs.py (the 5 strategies = pure data) · levels.py (stop/target levels)
  backtest/            sim.py (numba trade simulator + portfolio) · events.py · runner.py · metrics.py · costs.py
  optimize/search.py   walk-forward random/grid search, purge/embargo, sensitivity, final test
  predict/             estimator.py (shrinkage + comparables) · model.py (LightGBM bake-off)
  api/                 service.py · app.py (FastAPI + static UI)
frontend/              Vite + React + TS; charts via lightweight-charts
data/raw/{US,IN}/*.parquet · data/meta · results/{US,IN}/*.json|parquet
```
One feature registry feeds live screening, backtests and the API, so a feature has exactly one definition. Live screening computes on a trailing 700-bar window
(a test asserts last-row values equal full-history values). **Adding a strategy** = add a dict to `strategies/specs.py` (rules, states, levels, param_space); no engine changes.
**Adding a feature** = one `@feature` function in `indicators/panel.py`.

## Method summary (formulas: `docs/FORMULAS.md`)
* **Eligibility** (UI-configurable, per market): market cap, price, 20d avg traded value, ATR(14)/price band, ≥252 bars.
* **Strategies**: RS momentum, VCP (FORMING/READY/BREAKOUT), pullback continuation (PULLBACK/READY/CONFIRMED/INVALIDATED), sector rotation, mean reversion
  (OVERSOLD/READY/CONFIRMED/INVALIDATED). Confirmation states use setup conditions from bars *before* the trigger candle (`lag`), enforced structurally and by tests.
* **Execution model**: signal on close of bar *t* → entry at open *t+1* (+slippage); time exit at close *t+H*; stop checked before target within a bar; gaps fill at the open;
  trailing stops use prior bars only; stop fills pay extra slippage. Costs: per-market commission/regulatory bps, India STT/stamp, 20% STCG on gains (configurable).
* **Outcomes** per signal set × exit rule (fixed, %, ATR, trailing, technical) × horizon (1–5W): mean/median net, win rate, profit factor, MFE/MAE, benchmark-adjusted,
  Sharpe/Sortino/max-DD/CAGR from a capacity-limited portfolio sim, and probabilities of ±5/10/20/30% reported separately as **end-of-hold** vs **touched-during-trade**.
* **Baselines** run through the same machinery: buy-and-hold (SPY / NIFTYBEES), top-decile 126d momentum, 52-week-high momentum, timing-matched random picks from the eligible universe; plus confluence sets.
* **Optimiser**: chronological dev/test (final 20% untouched), rolling 3y/1y walk-forward with 25-day embargo and purged labels, objective = net annualised return on deployed capital
  subject to min trades / max drawdown / liquidity, robust score = mean − λ·std blended with a ridge surrogate (anti-narrow-peak), sensitivity heat-maps.
* **Estimates**: timing-matched-random prior → strategy/state mean → k-nearest comparable setups, empirical-Bayes shrinkage, cluster-adjusted effective sample size.
  LightGBM is trained and compared out-of-sample; it is retained only if it beats the baselines by a configured margin (currently it is not, in either market).
* **Targets** are technical (VCP measured move, prior high, EMA20) or the median favourable excursion of comparable setups — never arbitrary percentages.

## Known limitations
Survivorship / universe bias (above); current-share-count market caps; Yahoo data errors beyond the automatic checks (unadjusted-split repair, OHLC sanity blanking, missing-day report in `data/meta/*_validation.json`);
daily-rebalanced portfolio approximation; the first bar of "today" is dropped until the session has closed; India sector classification uses NSE macro-sectors from the Nifty 500 list; not investment advice.
