"""
XAUUSD Mean Reversion Backtest Engine — v2
Strategy: 3.0σ Bollinger Band exhaustion + ATR filter + SMA20 TP
Timeframe: M1 | Lookback: 2 years
Optimized: Fully vectorized via NumPy/Pandas — target <2min on Colab

v2 Changes (based on shadow data analysis):
- SL buffer: 1.75 → 2.5 pts  (stops too tight, wicks getting hunted)
- Dead-cut: 10 → 20 candles   (dead-cut exits were profitable, price needs time)
- ATR multiplier: 3.5 → 3.0   (was filtering too many valid setups — 19,218 of 19,535)
- Hour filter: only 09:00–15:00 UTC (best hours were 12:00, 13:00; widened window)
- Day filter: Tue–Fri only     (Wednesday/Friday best; Monday worst at 0.5%)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CONFIG = {
    # Indicator params
    "bb_period": 20,
    "bb_std": 3.0,
    "atr_period": 14,
    "atr_multiplier": 3.0,       # v2: lowered from 3.5 — was over-filtering

    # Entry / Exit
    "sl_buffer_points": 2.5,     # v2: widened from 1.75 — stops were getting hunted
    "dead_cut_candles": 20,      # v2: extended from 10 — price needs more time to revert

    # Risk
    "risk_per_trade_pct": 1.0,
    "initial_equity": 10_000,

    # Hour filter (UTC) — best hours from shadow data: 12:00, 13:00
    # Widened to 09:00–15:00 to catch London session core
    "hour_filter_start": 9,      # v2: new — 09:00 UTC = 12:00 EAT
    "hour_filter_end": 15,       # v2: new — 15:00 UTC = 18:00 EAT

    # Day filter — Mon was worst (0.5%), Tue–Fri retained
    "allowed_days": [1, 2, 3, 4],  # v2: new — Mon=0, Tue=1, Wed=2, Thu=3, Fri=4

    # Shadow data collection
    "collect_shadow_data": True,
}

# ─── INDICATORS ───────────────────────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized indicator computation."""
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values

    n = len(close)

    # Bollinger Bands (20-period SMA ± 3.0σ)
    bb_p = CONFIG["bb_period"]
    sma  = pd.Series(close).rolling(bb_p).mean().values
    std  = pd.Series(close).rolling(bb_p).std(ddof=0).values
    mult = CONFIG["bb_std"]
    upper = sma + mult * std
    lower = sma - mult * std

    # ATR (14-period, Wilder's)
    atr_p = CONFIG["atr_period"]
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low,
         np.maximum(np.abs(high - prev_close),
                    np.abs(low  - prev_close)))
    atr = pd.Series(tr).ewm(span=atr_p, adjust=False).mean().values

    df = df.copy()
    df["sma"]   = sma
    df["upper"] = upper
    df["lower"] = lower
    df["atr"]   = atr
    df["range"] = high - low

    return df


# ─── TIME GATE ────────────────────────────────────────────────────────────────

def apply_time_gate(df: pd.DataFrame) -> pd.DataFrame:
    """
    v2: Tighter session filter based on shadow data analysis.
    Hour: 09:00-15:00 UTC (London core + NY open)
    Days: Tue-Fri only (Monday excluded — lowest trigger rate 0.5%)
    """
    hour = df.index.hour
    dow  = df.index.dayofweek  # Mon=0 ... Fri=4

    hour_ok = (hour >= CONFIG["hour_filter_start"]) & (hour < CONFIG["hour_filter_end"])
    day_ok  = pd.Series(dow, index=df.index).isin(CONFIG["allowed_days"])

    df["in_session"] = hour_ok & day_ok.values
    return df


# ─── SIGNAL GENERATION (vectorized pre-scan) ──────────────────────────────────

def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-compute entry candidates:
    - Candle low < lower band  (long setup)
    - Candle high > upper band (short setup)
    - Candle range > 3.5x ATR  (exhaustion confirmed)
    - In session
    """
    df = df.copy()

    pierced_lower = df["low"]  < df["lower"]
    pierced_upper = df["high"] > df["upper"]
    exhaustion    = df["range"] > (CONFIG["atr_multiplier"] * df["atr"])
    in_session    = df["in_session"]

    df["long_setup"]  = pierced_lower & exhaustion & in_session
    df["short_setup"] = pierced_upper & exhaustion & in_session

    # Trigger: NEXT candle closes back inside the band
    # Long:  next close > lower band of THAT candle (close re-enters)
    # Short: next close < upper band of THAT candle
    df["next_close"]  = df["close"].shift(-1)
    df["next_lower"]  = df["lower"].shift(-1)
    df["next_upper"]  = df["upper"].shift(-1)

    df["long_trigger"]  = df["long_setup"]  & (df["next_close"] > df["next_lower"])
    df["short_trigger"] = df["short_setup"] & (df["next_close"] < df["next_upper"])

    return df


# ─── TRADE SIMULATION ─────────────────────────────────────────────────────────

def simulate_trades(df: pd.DataFrame) -> tuple[list, list]:
    """
    Walk forward trade simulation.
    Returns (trades, shadow_data).
    Uses index-based loop only for active trades (fast).
    """
    closes  = df["close"].values
    highs   = df["high"].values
    lows    = df["low"].values
    sma_arr = df["sma"].values
    lower   = df["lower"].values
    upper   = df["upper"].values

    long_trig  = df["long_trigger"].values
    short_trig = df["short_trigger"].values
    in_sess    = df["in_session"].values

    equity    = CONFIG["initial_equity"]
    risk_pct  = CONFIG["risk_per_trade_pct"] / 100
    sl_buf    = CONFIG["sl_buffer_points"]
    dead_cut  = CONFIG["dead_cut_candles"]

    trades      = []
    shadow_data = []  # spike events even if no trade taken
    in_trade    = False
    n           = len(closes)

    i = 0
    while i < n - dead_cut - 2:
        # ── Shadow data collection ───────────────────────────────────────────
        if CONFIG["collect_shadow_data"]:
            # Record every band pierce for later analysis
            if lows[i] < lower[i] or highs[i] > upper[i]:
                shadow_data.append({
                    "timestamp": df.index[i],
                    "direction": "long" if lows[i] < lower[i] else "short",
                    "close": closes[i],
                    "lower": lower[i],
                    "upper": upper[i],
                    "sma": sma_arr[i],
                    "range_vs_atr": df["range"].values[i] / df["atr"].values[i],
                    "in_session": bool(in_sess[i]),
                    "trigger_fired": bool(long_trig[i] or short_trig[i]),
                })

        if in_trade:
            i += 1
            continue

        # ── Long entry ───────────────────────────────────────────────────────
        if long_trig[i]:
            entry_price = closes[i + 1]       # execute on NEXT candle open (i+1 close used as proxy)
            setup_low   = lows[i]
            sl_price    = setup_low - sl_buf
            sl_dist     = entry_price - sl_price
            if sl_dist <= 0:
                i += 1
                continue
            tp_price    = sma_arr[i + 1]      # SMA at entry candle
            position_size = (equity * risk_pct) / sl_dist

            # Walk forward to find exit
            entry_idx = i + 1
            exit_price = None
            exit_reason = None
            for j in range(entry_idx + 1, min(entry_idx + dead_cut + 1, n)):
                if lows[j] <= sl_price:
                    exit_price  = sl_price
                    exit_reason = "SL"
                    break
                if highs[j] >= tp_price:
                    exit_price  = tp_price
                    exit_reason = "TP"
                    break
            else:
                exit_price  = closes[min(entry_idx + dead_cut, n - 1)]
                exit_reason = "DEAD_CUT"

            pnl = (exit_price - entry_price) * position_size
            equity += pnl

            trades.append({
                "entry_time":  df.index[entry_idx],
                "exit_time":   df.index[min(entry_idx + dead_cut, n - 1)],
                "direction":   "long",
                "entry":       round(entry_price, 3),
                "sl":          round(sl_price, 3),
                "tp":          round(tp_price, 3),
                "exit":        round(exit_price, 3),
                "sl_dist":     round(sl_dist, 3),
                "size":        round(position_size, 4),
                "pnl":         round(pnl, 2),
                "equity":      round(equity, 2),
                "reason":      exit_reason,
            })
            i = entry_idx + 1
            continue

        # ── Short entry ──────────────────────────────────────────────────────
        if short_trig[i]:
            entry_price = closes[i + 1]
            setup_high  = highs[i]
            sl_price    = setup_high + sl_buf
            sl_dist     = sl_price - entry_price
            if sl_dist <= 0:
                i += 1
                continue
            tp_price    = sma_arr[i + 1]
            position_size = (equity * risk_pct) / sl_dist

            entry_idx = i + 1
            exit_price = None
            exit_reason = None
            for j in range(entry_idx + 1, min(entry_idx + dead_cut + 1, n)):
                if highs[j] >= sl_price:
                    exit_price  = sl_price
                    exit_reason = "SL"
                    break
                if lows[j] <= tp_price:
                    exit_price  = tp_price
                    exit_reason = "TP"
                    break
            else:
                exit_price  = closes[min(entry_idx + dead_cut, n - 1)]
                exit_reason = "DEAD_CUT"

            pnl = (entry_price - exit_price) * position_size
            equity += pnl

            trades.append({
                "entry_time":  df.index[entry_idx],
                "exit_time":   df.index[min(entry_idx + dead_cut, n - 1)],
                "direction":   "short",
                "entry":       round(entry_price, 3),
                "sl":          round(sl_price, 3),
                "tp":          round(tp_price, 3),
                "exit":        round(exit_price, 3),
                "sl_dist":     round(sl_dist, 3),
                "size":        round(position_size, 4),
                "pnl":         round(pnl, 2),
                "equity":      round(equity, 2),
                "reason":      exit_reason,
            })
            i = entry_idx + 1
            continue

        i += 1

    return trades, shadow_data


# ─── METRICS ──────────────────────────────────────────────────────────────────

def compute_metrics(trades: list, initial_equity: float) -> dict:
    if not trades:
        return {"error": "No trades generated"}

    df = pd.DataFrame(trades)

    wins     = df[df["pnl"] > 0]
    losses   = df[df["pnl"] <= 0]
    total    = len(df)
    win_rate = len(wins) / total * 100

    gross_profit = wins["pnl"].sum()
    gross_loss   = abs(losses["pnl"].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    equity_curve = df["equity"].values
    peak         = np.maximum.accumulate(equity_curve)
    drawdown     = (peak - equity_curve) / peak * 100
    max_dd       = drawdown.max()

    avg_win  = wins["pnl"].mean()   if len(wins)   > 0 else 0
    avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0
    rr_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    final_equity = df["equity"].iloc[-1]
    net_pnl      = final_equity - initial_equity
    roi          = net_pnl / initial_equity * 100

    by_reason = df.groupby("reason")["pnl"].agg(["count", "sum", "mean"])

    return {
        "total_trades":    total,
        "win_rate":        round(win_rate, 2),
        "profit_factor":   round(profit_factor, 3),
        "max_drawdown_pct":round(max_dd, 2),
        "net_pnl":         round(net_pnl, 2),
        "roi_pct":         round(roi, 2),
        "avg_win":         round(avg_win, 2),
        "avg_loss":        round(avg_loss, 2),
        "rr_ratio":        round(rr_ratio, 3),
        "final_equity":    round(final_equity, 2),
        "by_reason":       by_reason.to_dict(),
        "longs":           int((df["direction"] == "long").sum()),
        "shorts":          int((df["direction"] == "short").sum()),
    }

