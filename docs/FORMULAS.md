# Formulas and rules

Conventions (code: `screener/indicators/core.py`, kernels in `kernels.py`). All computed on dividend-adjusted OHLC (price/liquidity floors use unadjusted close).
SMA/rolling stats are NaN unless the full window is valid — gaps are never filled.

| Indicator | Definition |
|---|---|
| Return_n | C[t]/C[t−n] − 1 (n = 5,10,15,20,25,60,120,252 via `ret`) |
| SMA_n / EMA_n | mean of last n closes / recursive α=2/(n+1), `adjust=False`, min_periods=n |
| Wilder(x,n) | recursive α=1/n |
| TR, ATR_n | max(H−L, \|H−C₋₁\|, \|L−C₋₁\|); Wilder(TR,n). ATR% = ATR/C |
| RSI_n | 100 − 100/(1+Wilder(gain)/Wilder(loss)) |
| ADX_n | Wilder(100·\|+DI − −DI\|/(+DI + −DI)), DI from Wilder-smoothed directional movement / ATR |
| MACD | EMA12−EMA26, signal EMA9, histogram |
| RVOL_n | V[t]/mean(V[t−n..t−1]) (today excluded) |
| Share turnover | mean(V, 20)/shares outstanding; percentile = cross-sectional rank (0–100) across the market's universe that day |
| RS score | 0.2·(R20−B20) + 0.5·(R60−B60) + 0.3·(R120−B120), B = benchmark return; RS percentile = cross-sectional rank (average ties) |
| Bollinger | SMA20 ± 2·σ20 (population); bandwidth = (U−L)/SMA20; bandwidth percentile = rank of today's value among the **previous** 252 values |
| Z-score_n | (C − SMA_n)/σ_n |
| Kaufman ER_n | \|C[t]−C[t−n]\| / Σ\|ΔC\| over n bars; for pullbacks measured at the pullback high (excludes the pullback) |
| Range_10 | (max H − min L over 10 bars)/C |
| Drawdown from 20d high | 1 − C/max(H, 20) ; pullback duration = bars since that high |
| Pullback volume ratio | mean V over bars after the high / mean V over the 10 bars ending at the high |
| Swing pivots | high at i if H[i] > H[i−m] and ≥ H[i+m], m=1..k (k=3); **confirmed only at i+k** (no look-ahead) |
| VCP structure | segments anchored on confirmed pivot highs (lookback 80); depth = (pivot − segment low)/pivot; chain = most-recent run of strictly smaller depths with strictly rising lows; resistance = highest confirmed pivot high in lookback |
| Sector index | equal-weight mean of constituent daily returns (clipped ±50%), sector needs ≥3 (rank ≥5) valid stocks |
| Sector acceleration | min(rate₅−rate₂₀, rate₁₀−rate₆₀), rate_n = benchmark-adjusted n-day return / n |
| Sector breadth | share of constituents with C > SMA20 |

## Strategy rules (defaults; every threshold is a parameter in `strategies/specs.py` and editable in the UI)
1. **RS Momentum** — 5d ∈ [2%,15%]; 20d > 10%; 60d > 20%; RS pct > 90; turnover pct > 80; within 10% of 52w high; C > EMA20 > SMA50; RSI14 ∈ [55,80]. State QUALIFIED. Stop EMA20 − 1·ATR.
2. **VCP** — 60d > 15%; RS > 80; range10 < 8%; ATR5/ATR20 < 0.75; Vol5/Vol50 < 0.7; BB-bandwidth pct < 20; ≥2 progressive contractions with higher lows.
   FORMING = contraction; READY = contraction and close within 3% below resistance; BREAKOUT = close > resistance(t−1) and RVOL > 1.5, with contraction and proximity evaluated on bars **before** the candle (within 3 prior bars). Stop = last swing low − 0.5·ATR; target = resistance + (resistance − base low).
3. **Pullback** — 60d > 20%; RS > 80; EMA20 > SMA50 > SMA200; drawdown 5–15% from 20d high; 3–10 bars since high; within 3% of EMA20; C > SMA50; RSI ∈ [40,55]; pullback/advance volume < 0.8 (+ optional ER floor).
   PULLBACK = setup; READY = within 1.5% of EMA20; CONFIRMED = setup on prior bars and close > previous high; INVALIDATED = close < structural support (max(pre-advance swing low, SMA50)) shortly after a setup. Target = prior 20d high.
4. **Sector rotation** — sector 5d > 0; sector 20d benchmark-adjusted rank in top 20%; accelerating; breadth > 60%; stock RS within sector ≥ 90th pct; 20d > 8%; RVOL > 1.2; C > EMA20, SMA50.
5. **Mean reversion** — 5d ∈ [−20%,−8%]; RSI2 < 10; RSI14 < 35; Z20 < −2; C < lower BB; C > SMA200. OVERSOLD = all; READY = oversold and no new low while still outside the band; CONFIRMED = oversold on a prior bar and close back inside the band; INVALIDATED = close below (5-day low − 0.5·ATR) or SMA200. Target = EMA20.

## Backtest accounting
Net trade return = exit·(1−fee_sell)/(entry·(1+fee_buy)) − 1 − tax·max(·,0); slippage is inside entry/exit prices. Portfolio return_t = Σ wᵢ·rᵢ,t over open positions
(max N concurrent, one position per ticker, RS-ranked when slots are scarce). Sharpe/Sortino use daily returns ×√252 (risk-free configurable, default 0). Optimiser objective =
mean(daily return)·252 / mean(exposure).

## Estimator
Level 0 prior: timing-matched random picks. Level 1: group mean with weight n_eff/(n_eff+20). Level 2: K=120 nearest comparable setups (standardised RS pct, 20d return, ATR%, RVOL, RSI14, distance to high, EMA20 distance, market trend), weight k_eff/(k_eff+40).
n_eff = Kish effective size over ISO-week clusters. Win/hit probabilities shrunk with κ=30. CI = μ ± 1.96·sd/√n_ci. Preferred holding period = argmax over H of mean / |ES10| (expected shortfall of the worst 10% of outcomes).
