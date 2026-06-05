"""
Telegram Reporter
Sends backtest summary + equity curve image to your Telegram bot.
"""

import requests
import os
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd


def send_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
    }, timeout=15)
    return resp.ok


def send_photo(token: str, chat_id: str, img_bytes: bytes, caption: str = "") -> bool:
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    resp = requests.post(url, data={
        "chat_id": chat_id,
        "caption": caption,
        "parse_mode": "Markdown",
    }, files={"photo": ("chart.png", img_bytes, "image/png")}, timeout=30)
    return resp.ok


def build_equity_chart(trades: list) -> bytes:
    df = pd.DataFrame(trades)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), facecolor="#0d1117")
    fig.subplots_adjust(hspace=0.35)

    # Equity curve
    ax1 = axes[0]
    ax1.set_facecolor("#0d1117")
    equity = df["equity"].values
    color  = ["#26a641" if p > 0 else "#da3633" for p in df["pnl"]]
    ax1.plot(range(len(equity)), equity, color="#58a6ff", linewidth=1.2, zorder=2)
    ax1.fill_between(range(len(equity)), equity, equity[0], alpha=0.15, color="#58a6ff")
    ax1.set_title("Equity Curve", color="white", fontsize=11, pad=8)
    ax1.tick_params(colors="gray")
    ax1.spines[:].set_color("#30363d")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax1.set_xlabel("Trade #", color="gray", fontsize=9)

    # Trade PnL bars
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    pnls = df["pnl"].values
    bars = ax2.bar(range(len(pnls)), pnls,
                   color=["#26a641" if p > 0 else "#da3633" for p in pnls],
                   width=0.8, zorder=2)
    ax2.axhline(0, color="#30363d", linewidth=0.8)
    ax2.set_title("Per-Trade P&L", color="white", fontsize=11, pad=8)
    ax2.tick_params(colors="gray")
    ax2.spines[:].set_color("#30363d")
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax2.set_xlabel("Trade #", color="gray", fontsize=9)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    buf.seek(0)
    return buf.read()


def report_backtest(token: str, chat_id: str, metrics: dict, trades: list,
                    shadow_stats: dict | None = None):
    """Send full backtest report to Telegram."""

    reason = metrics.get("by_reason", {})
    reason_str = ""
    for r, stats in reason.get("count", {}).items():
        cnt  = int(stats)
        pnl  = reason.get("sum",  {}).get(r, 0)
        reason_str += f"  {r}: {cnt} trades | ${pnl:,.0f}\n"

    shadow_str = ""
    if shadow_stats:
        shadow_str = (
            f"\n*Shadow Data (all band pierces):*\n"
            f"  Total spikes: {shadow_stats['total']}\n"
            f"  Triggered trades: {shadow_stats['triggered']} "
            f"({shadow_stats['trigger_rate']:.1f}%)\n"
            f"  Session filtered: {shadow_stats['session_filtered']}\n"
            f"  ATR filtered: {shadow_stats['atr_filtered']}\n"
        )

    msg = (
        f"*XAUUSD Mean Reversion Backtest*\n"
        f"━━━━━━━━━━━━━━━━━━━━━\n"
        f"*Period:* 2 Years | M1\n"
        f"*Initial Equity:* $10,000\n\n"
        f"*Results:*\n"
        f"  Total Trades: {metrics['total_trades']}\n"
        f"  Win Rate: {metrics['win_rate']}%\n"
        f"  Profit Factor: {metrics['profit_factor']}\n"
        f"  Max Drawdown: {metrics['max_drawdown_pct']}%\n"
        f"  Net P&L: ${metrics['net_pnl']:,.2f}\n"
        f"  ROI: {metrics['roi_pct']}%\n"
        f"  Final Equity: ${metrics['final_equity']:,.2f}\n\n"
        f"*Trade Stats:*\n"
        f"  Avg Win: ${metrics['avg_win']:,.2f}\n"
        f"  Avg Loss: ${metrics['avg_loss']:,.2f}\n"
        f"  R:R Ratio: {metrics['rr_ratio']}\n"
        f"  Longs: {metrics['longs']} | Shorts: {metrics['shorts']}\n\n"
        f"*Exit Breakdown:*\n{reason_str}"
        f"{shadow_str}"
    )

    send_message(token, chat_id, msg)

    if trades:
        img = build_equity_chart(trades)
        send_photo(token, chat_id, img,
                   caption=f"Equity curve — {metrics['total_trades']} trades | {metrics['win_rate']}% WR")
