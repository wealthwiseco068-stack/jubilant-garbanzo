# XAUUSD Mean Reversion Backtest

**Strategy:** 3.0σ Bollinger Band exhaustion + ATR (3.5×) filter + SMA20 TP  
**Timeframe:** M1 | **Lookback:** 2 years  
**Data:** OANDA API (live or practice)  
**Target runtime:** < 2 minutes on Colab free tier

---

## Repo Structure

```
xauusd-mean-reversion/
├── XAUUSD_Mean_Reversion_Backtest.ipynb  ← Run this in Colab
├── backtest.py          ← Core engine (indicators, signals, simulation, metrics)
├── data_fetcher.py      ← OANDA parallel M1 data fetcher with parquet cache
├── telegram_reporter.py ← Sends results + equity chart to Telegram
├── shadow_analyzer.py   ← Analyzes all band pierces (edge research layer)
├── data/                ← Auto-created, holds parquet cache
├── results/             ← Auto-created, holds trades.csv / metrics.json
└── logs/
```

---

## Setup

### 1. Fork / clone this repo to your GitHub account

### 2. Open the notebook in Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/xauusd-mean-reversion/blob/main/XAUUSD_Mean_Reversion_Backtest.ipynb)

### 3. Add Colab Secrets (recommended)
Runtime → Manage Secrets → Add:
- `OANDA_TOKEN` — your OANDA API token
- `TG_TOKEN` — your Telegram bot token
- `TG_CHAT_ID` — your Telegram chat/channel ID

### 4. Run all cells top to bottom

---

## Strategy Logic

### Entry (Long)
1. Candle low pierces **below** the 3.0σ lower Bollinger Band
2. Candle range exceeds **3.5× ATR(14)** — confirms exhaustion spike
3. Next candle **closes back inside** the lower band — confirms absorption
4. Market buy at that candle's close

### Entry (Short)
Mirror of the above using the upper band.

### Exit
- **TP:** SMA(20) at entry time — snap back to fair value
- **SL:** 1.75 points beyond the exhaustion wick extreme
- **Dead-cut:** force-close after 10 M1 candles if neither TP/SL hit

### Time Gate
- Blocked: 21:00–03:00 EAT (18:00–00:00 UTC) — low-liquidity dead zone
- Active: Asia, London, NY sessions

---

## Shadow Data Collection

Every band-pierce event is logged regardless of whether a trade is taken.  
This gives you a second dataset to analyze:

- Which hours produce the most *triggered* setups
- Which direction (long/short) has higher trigger rates
- What ATR ratio separates reversals from continuations
- Day-of-week patterns

Use `shadow_analyzer.py` to surface these patterns and tighten filters over time.

---

## Performance Notes

- Data fetch: parallelized across 8 threads → ~60–90s for 2yr M1
- Indicators: fully vectorized NumPy/Pandas — < 5s
- Simulation: index-based walk-forward, skips non-signal candles — < 10s
- Parquet cache: second run loads in < 1s

---

## Risk Parameters (defaults)
| Parameter | Value |
|-----------|-------|
| Initial equity | $10,000 |
| Risk per trade | 1% |
| BB period | 20 |
| BB std dev | 3.0σ |
| ATR period | 14 |
| ATR multiplier | 3.5× |
| SL buffer | 1.75 points |
| Dead-cut | 10 M1 candles |
