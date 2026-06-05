"""
OANDA M1 Data Fetcher for XAUUSD
Fetches 2 years of M1 candles in parallel chunks.
OANDA max per request: 5000 candles → ~3.47 days of M1
2 years ≈ 730 days → ~210 requests (parallelized via ThreadPoolExecutor)
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import os

OANDA_BASE    = "https://api-fxtrade.oanda.com"   # live
OANDA_BASE_PT = "https://api-fxpractice.oanda.com" # practice

MAX_CANDLES_PER_REQUEST = 4500   # stay under 5000 limit
INSTRUMENT = "XAU_USD"
GRANULARITY = "M1"
MAX_WORKERS = 8   # parallel threads — safe for OANDA rate limits


def fetch_chunk(session: requests.Session, base_url: str, account_token: str,
                from_dt: datetime, to_dt: datetime) -> pd.DataFrame | None:
    """Fetch a single chunk of M1 candles."""
    headers = {
        "Authorization": f"Bearer {account_token}",
        "Content-Type": "application/json",
    }
    params = {
        "granularity": GRANULARITY,
        "from": from_dt.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"),
        "to":   to_dt.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"),
        "price": "M",   # midpoint
    }
    url = f"{base_url}/v3/instruments/{INSTRUMENT}/candles"

    for attempt in range(3):
        try:
            resp = session.get(url, headers=headers, params=params, timeout=30)
            resp.raise_for_status()
            candles = resp.json().get("candles", [])
            if not candles:
                return None

            rows = []
            for c in candles:
                if not c.get("complete", True):
                    continue
                mid = c["mid"]
                rows.append({
                    "time":  pd.Timestamp(c["time"]),
                    "open":  float(mid["o"]),
                    "high":  float(mid["h"]),
                    "low":   float(mid["l"]),
                    "close": float(mid["c"]),
                    "volume": int(c.get("volume", 0)),
                })
            if not rows:
                return None
            return pd.DataFrame(rows).set_index("time")

        except requests.exceptions.HTTPError as e:
            if resp.status_code == 429:
                time.sleep(2 ** attempt)  # exponential backoff
            else:
                print(f"  HTTP error: {e} | chunk {from_dt.date()}")
                return None
        except Exception as e:
            print(f"  Error fetching chunk {from_dt.date()}: {e}")
            time.sleep(1)

    return None


def fetch_2yr_m1(oanda_token: str, practice: bool = True,
                 cache_path: str = "data/xauusd_m1_2yr.parquet") -> pd.DataFrame:
    """
    Fetch 2 years of XAUUSD M1 data.
    Caches to parquet — subsequent runs load instantly.
    """
    # ── Load from cache if fresh enough ─────────────────────────────────────
    if os.path.exists(cache_path):
        cached = pd.read_parquet(cache_path)
        age_days = (datetime.now(timezone.utc) - cached.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)).days
        if age_days < 1:
            print(f"  Loaded {len(cached):,} candles from cache.")
            return cached
        print(f"  Cache is {age_days} day(s) old — refreshing...")

    base_url = OANDA_BASE_PT if practice else OANDA_BASE

    end_dt   = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=730)

    # Build chunk windows
    chunk_minutes = MAX_CANDLES_PER_REQUEST
    chunks = []
    t = start_dt
    while t < end_dt:
        t_end = min(t + timedelta(minutes=chunk_minutes), end_dt)
        chunks.append((t, t_end))
        t = t_end

    print(f"  Fetching {len(chunks)} chunks across {MAX_WORKERS} threads...")

    session = requests.Session()
    results = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(fetch_chunk, session, base_url, oanda_token, c[0], c[1]): i
            for i, c in enumerate(chunks)
        }
        done = 0
        for future in as_completed(futures):
            idx = futures[future]
            df_chunk = future.result()
            if df_chunk is not None:
                results[idx] = df_chunk
            done += 1
            if done % 20 == 0:
                print(f"    {done}/{len(chunks)} chunks done...")

    if not results:
        raise ValueError("No data fetched. Check your OANDA token and account type.")

    df = pd.concat([results[k] for k in sorted(results.keys())])
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    # Remove weekends (gold market closed Sat/Sun UTC)
    df = df[df.index.dayofweek < 5]

    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)
    df.to_parquet(cache_path)
    print(f"  Fetched & cached {len(df):,} candles ({df.index[0].date()} → {df.index[-1].date()})")

    return df
