"""
Hyperliquid Perpetuals Adapter (Top-15 & Top-6, 4h or 1d bars).
Primary source: Hyperliquid Public Info API (https://api.hyperliquid.xyz/info)
  - No API key required
  - Real hourly funding rates aggregated cleanly to bar frequency
  - Accessible globally including US GitHub Actions runners (no Binance geo-block)
"""

import json
import subprocess
import time
import numpy as np
import pandas as pd
from .base import MarketDataAdapter, UniverseConfig

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HL_URL = "https://api.hyperliquid.xyz/info"

SYMBOLS_TOP6 = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
SYMBOLS_TOP15 = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE",
    "AVAX", "SUI", "ADA", "DOT", "LINK", "AAVE", "UNI", "ARB", "LTC",
]


def _hl_post(payload: dict, retries: int = 4):
    body = json.dumps(payload)
    last_err = None
    for attempt in range(retries):
        try:
            out = subprocess.check_output(
                [
                    "curl", "-sS", "--max-time", "30",
                    "-H", "Content-Type: application/json",
                    "-A", UA,
                    "-d", body,
                    HL_URL,
                ],
                timeout=35,
            )
            data = json.loads(out.decode("utf-8"))
            if isinstance(data, list):
                return data
            last_err = RuntimeError(f"Unexpected Hyperliquid response: {str(data)[:160]}")
        except Exception as exc:
            last_err = exc
        time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Hyperliquid API failed after {retries} retries: {last_err}")


class CryptoAdapter(MarketDataAdapter):
    def __init__(self, universe_size: str = "top15", interval: str = "4h"):
        if universe_size not in ("top6", "top15"):
            raise ValueError(f"universe_size must be 'top6' or 'top15', got {universe_size}")
        if interval not in ("4h", "1d"):
            raise ValueError(f"interval must be '4h' or '1d', got {interval}")
        self.universe_size = universe_size
        self.interval = interval

    def get_universe(self) -> UniverseConfig:
        symbols = list(SYMBOLS_TOP15 if self.universe_size == "top15" else SYMBOLS_TOP6)
        n = len(symbols)
        idx = {s: i for i, s in enumerate(symbols)}
        Bp, Bn = np.zeros((n, n)), np.zeros((n, n))

        # Sector co-movement clusters in BTC-residual space
        clusters = [
            ["ETH", "SOL", "BNB", "AVAX", "SUI", "ADA", "DOT"],   # Smart-contract L1s
            ["ETH", "LINK", "AAVE", "UNI", "ARB"],                # Ethereum DeFi / L2
            ["XRP", "LTC", "DOGE", "ADA"],                        # Legacy / Retail Payment
            ["BTC", "ETH"],                                       # Majors bridge
        ]
        for cl in clusters:
            present = [idx[s] for s in cl if s in idx]
            for a in present:
                for b in present:
                    if a != b:
                        Bp[a, b] = 1.0

        # Anti-coordination: BTC dominance rotation vs high-beta alts
        for alt in ["SOL", "DOGE", "SUI", "AVAX", "ARB"]:
            if "BTC" in idx and alt in idx:
                u, v = idx["BTC"], idx[alt]
                Bn[u, v] = 1.0
                Bn[v, u] = 1.0
        Bn[Bp > 0] = 0.0

        w_prior = np.ones(n)
        if "BTC" in idx:
            w_prior[idx["BTC"]] = 2.5
        if "ETH" in idx:
            w_prior[idx["ETH"]] = 2.0
        for m in ["SOL", "BNB", "XRP"]:
            if m in idx:
                w_prior[idx[m]] = 1.4
        w_prior = w_prior / np.sum(w_prior)

        rev_mask = np.array([s != "BTC" for s in symbols], dtype=bool)
        is_4h = self.interval == "4h"
        periods_per_year = 365.0 * 6.0 if is_4h else 365.0
        single_cap = 0.15 if self.universe_size == "top15" else 0.25

        return UniverseConfig(
            name=f"crypto_{self.universe_size}_{self.interval}",
            symbols=symbols,
            B_pos=Bp,
            B_neg=Bn,
            w_prior=w_prior,
            rev_active_mask=rev_mask,
            factor_index=0,  # BTC is the 1-Factor common hub
            periods_per_year=periods_per_year,
            fee_bps=np.array([2.0] * n),  # Post-Only Maker fee (Hyperliquid conservative)
            max_single_day_abs_ret=0.35,
            vol_floor_ann=0.35,           # Ex-ante vol floor against volatility-coil traps
            single_asset_cap_frac=single_cap,
            calib_interval_steps=42 if is_4h else 7,  # Weekly Potts re-calibration
            l1_band=1.40 if is_4h else 0.90,
            gamma_carry=0.08 if is_4h else 0.20,
            vol_span=18 if is_4h else 30,             # 3 days on 4h
            cov_window=60 if is_4h else 45,           # 10 days on 4h
            carry_smooth_bars=6 if is_4h else 1,      # 24h rolling mean carry
            bar_freq=self.interval,
        )

    def _fetch_hl_candles(self, coin: str, start_ms: int, end_ms: int) -> pd.Series:
        rows = _hl_post({
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": self.interval, "startTime": start_ms, "endTime": end_ms},
        })
        if not rows:
            raise RuntimeError(f"Empty Hyperliquid candle response for {coin}")
        df = pd.DataFrame(rows)
        df["dt"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_localize(None)
        s = df.drop_duplicates("t").set_index("dt")["c"].astype(float).sort_index()
        return s.rename(coin)

    def _fetch_hl_funding_ann_pct(self, coin: str, start_ms: int, end_ms: int) -> pd.Series:
        rows = []
        cur = start_ms
        while cur < end_ms:
            chunk = _hl_post({"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": end_ms})
            if not chunk:
                break
            rows.extend(chunk)
            last_t = chunk[-1]["time"]
            if last_t <= cur or len(chunk) < 400:
                break
            cur = last_t + 1
            time.sleep(0.06)
        if not rows:
            return pd.Series(dtype=float, name=coin)
        df = pd.DataFrame(rows)
        df["dt"] = pd.to_datetime(df["time"], unit="ms", utc=True).dt.tz_localize(None)
        df["fundingRate"] = df["fundingRate"].astype(float)
        rule = "4h" if self.interval == "4h" else "1D"
        ppy = 365.0 * 6.0 if self.interval == "4h" else 365.0
        # Carry convention: positive carry when shorting positive funding => carry = -fundingRate
        bar_sum = df.set_index("dt")["fundingRate"].resample(rule).sum().sort_index()
        return (-bar_sum * ppy * 100.0).rename(coin)

    def fetch_history(self, lookback_days: int = 35) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        uni = self.get_universe()
        now_utc = pd.Timestamp.now(tz="UTC")
        # Exclude the currently forming incomplete candle by flooring to bar boundary
        if self.interval == "4h":
            end_ts = now_utc.floor("4h") - pd.Timedelta(milliseconds=1)
        else:
            end_ts = now_utc.floor("1D") - pd.Timedelta(milliseconds=1)
        start_ts = end_ts - pd.Timedelta(days=lookback_days)
        start_ms = int(start_ts.timestamp() * 1000)
        end_ms = int(end_ts.timestamp() * 1000)

        closes, carries = {}, {}
        for s in uni.symbols:
            closes[s] = self._fetch_hl_candles(s, start_ms, end_ms)
            carries[s] = self._fetch_hl_funding_ann_pct(s, start_ms, end_ms)
            time.sleep(0.08)

        prices_df = pd.DataFrame(closes).dropna()
        carry_df = pd.DataFrame(carries).reindex(prices_df.index).ffill().fillna(0.0)
        latest_px = prices_df.iloc[-1]
        return prices_df, carry_df, latest_px
