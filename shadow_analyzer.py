"""
Shadow Data Analyzer
Analyzes all band-pierce events (whether or not a trade was taken)
to surface hidden patterns: best hours, ATR thresholds, session quality, etc.
This is your edge research layer.
"""

import pandas as pd
import numpy as np


def analyze_shadow_data(shadow_data: list) -> dict:
    """
    Takes the raw shadow_data list from simulate_trades()
    and returns structured insights.
    """
    if not shadow_data:
        return {}

    df = pd.DataFrame(shadow_data)
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    df["dow"]  = pd.to_datetime(df["timestamp"]).dt.day_name()

    total     = len(df)
    triggered = df["trigger_fired"].sum()
    in_sess   = df["in_session"].sum()
    sess_filtered = total - in_sess

    # ATR filter: how many were exhaustion-confirmed
    # (all shadow data includes non-ATR spikes since we log all pierces)
    atr_confirmed = (df["range_vs_atr"] >= 3.5).sum()
    atr_filtered  = total - atr_confirmed

    # Best hours for triggers (UTC)
    hour_stats = df[df["trigger_fired"]].groupby("hour").size().sort_values(ascending=False)

    # Direction split
    dir_stats = df.groupby("direction")["trigger_fired"].agg(["sum", "count"])
    dir_stats["rate"] = dir_stats["sum"] / dir_stats["count"] * 100

    # Day of week
    dow_stats = df.groupby("dow")["trigger_fired"].agg(["sum", "count"])
    dow_stats["rate"] = dow_stats["sum"] / dow_stats["count"] * 100

    # ATR ratio distribution for triggered vs non-triggered
    triggered_atr = df[df["trigger_fired"]]["range_vs_atr"].describe()
    missed_atr    = df[~df["trigger_fired"]]["range_vs_atr"].describe()

    stats = {
        "total":           total,
        "triggered":       int(triggered),
        "trigger_rate":    round(triggered / total * 100, 1) if total > 0 else 0,
        "session_filtered": int(sess_filtered),
        "atr_filtered":    int(atr_filtered),
        "best_hours_utc":  hour_stats.head(5).to_dict(),
        "direction_stats": dir_stats.to_dict(),
        "dow_stats":       dow_stats.to_dict(),
        "triggered_atr_stats": triggered_atr.to_dict(),
        "missed_atr_stats":    missed_atr.to_dict(),
    }

    return stats


def print_shadow_report(stats: dict):
    if not stats:
        print("No shadow data.")
        return

    print("\n" + "="*55)
    print("  SHADOW DATA REPORT")
    print("="*55)
    print(f"  Total band pierces:    {stats['total']:,}")
    print(f"  Triggers fired:        {stats['triggered']:,}  ({stats['trigger_rate']}%)")
    print(f"  Session-gated out:     {stats['session_filtered']:,}")
    print(f"  ATR-filtered out:      {stats['atr_filtered']:,}")

    print(f"\n  Best hours (UTC) for triggered trades:")
    for hour, count in stats["best_hours_utc"].items():
        print(f"    {hour:02d}:00  →  {count} triggers")

    print(f"\n  Direction breakdown:")
    dir_s = stats["direction_stats"]
    for d in ["long", "short"]:
        if d in dir_s.get("sum", {}):
            trig = dir_s["sum"][d]
            tot  = dir_s["count"][d]
            rate = dir_s["rate"][d]
            print(f"    {d.upper():5s}: {int(trig)}/{int(tot)} → {rate:.1f}% trigger rate")

    print(f"\n  Day-of-week trigger rates:")
    dow_s = stats["dow_stats"]
    for day, rate in sorted(dow_s.get("rate", {}).items(), key=lambda x: -x[1]):
        count = dow_s["sum"].get(day, 0)
        print(f"    {day:10s}: {rate:.1f}%  ({int(count)} triggers)")

    print(f"\n  ATR ratio — triggered trades:")
    atr_t = stats.get("triggered_atr_stats", {})
    print(f"    mean={atr_t.get('mean', 0):.2f}  "
          f"min={atr_t.get('min', 0):.2f}  "
          f"max={atr_t.get('max', 0):.2f}  "
          f"75th={atr_t.get('75%', 0):.2f}")
    print("="*55)
