"""
10-FX Macro Adapter (EUR, JPY, AUD, NZD, CHF, MXN, BRL, ZAR, PLN, KRW vs USD).
Uses free public Yahoo Finance + FRED endpoints for paper prototyping,
with a clean drop-in hook to swap in OANDA/IBKR API feeds.
"""

import io
import json
import subprocess
import urllib.parse
import numpy as np
import pandas as pd
from .base import MarketDataAdapter, UniverseConfig

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


class FXAdapter(MarketDataAdapter):
    def get_universe(self) -> UniverseConfig:
        symbols = ["EUR", "JPY", "AUD", "NZD", "CHF", "MXN", "BRL", "ZAR", "PLN", "KRW"]
        n = len(symbols)
        Bp, Bn = np.zeros((n, n)), np.zeros((n, n))
        for u, v in [
            (0, 4), (4, 0), (0, 8), (8, 0), (4, 8), (8, 4),
            (2, 3), (3, 2), (2, 7), (7, 2), (2, 9), (9, 2),
            (5, 6), (6, 5), (5, 7), (7, 5), (6, 7), (7, 6),
            (1, 9), (9, 1), (1, 4), (4, 1),
        ]:
            Bp[u, v] = 1.0
        for u, v in [(1, 5), (5, 1), (1, 6), (6, 1), (1, 7), (7, 1), (4, 5), (5, 4), (4, 6), (6, 4)]:
            Bn[u, v] = 1.0
        Bn[Bp > 0] = 0.0
        w_prior = np.array([0.16, 0.14, 0.10, 0.08, 0.10, 0.10, 0.08, 0.08, 0.08, 0.08])
        rev_mask = np.array([False] * 5 + [True] * 5)  # EM-only Reversal
        fee_bps = np.array([0.5] * 5 + [1.5] * 5)
        return UniverseConfig(
            name="fx_10",
            symbols=symbols,
            B_pos=Bp,
            B_neg=Bn,
            w_prior=w_prior,
            rev_active_mask=rev_mask,
            factor_index=None,  # Equal-weighted USD basket factor
            periods_per_year=252.0,
            fee_bps=fee_bps,
            max_single_day_abs_ret=0.12,
        )

    def _fetch_yahoo(self, ticker: str, range_str: str = "6mo") -> pd.Series:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range={range_str}&interval=1d"
        out = subprocess.check_output(["curl", "-sS", "--retry", "3", "-A", UA, url], timeout=20)
        res = json.loads(out.decode("utf-8"))["chart"]["result"][0]
        dt = pd.to_datetime(res["timestamp"], unit="s", utc=True).normalize().tz_localize(None)
        s = pd.Series(res["indicators"]["quote"][0]["close"], index=dt).dropna()
        return s[~s.index.duplicated(keep="last")]

    def _fetch_fred(self, sid: str) -> pd.Series:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        out = subprocess.check_output(["curl", "-sS", "--retry", "3", "-A", UA, url], timeout=20).decode("utf-8")
        df = pd.read_csv(io.StringIO(out), parse_dates=["observation_date"], index_col="observation_date")
        return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().shift(1).dropna()

    def fetch_history(self, lookback_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        tickers = {
            "EUR": ("EURUSD=X", +1.0), "JPY": ("JPY=X", -1.0), "AUD": ("AUDUSD=X", +1.0),
            "NZD": ("NZDUSD=X", +1.0), "CHF": ("CHF=X", -1.0), "MXN": ("MXN=X", -1.0),
            "BRL": ("BRL=X", -1.0), "ZAR": ("ZAR=X", -1.0), "PLN": ("PLN=X", -1.0), "KRW": ("KRW=X", -1.0),
        }
        px_cols = {}
        for ccy, (tk, sign) in tickers.items():
            s = self._fetch_yahoo(tk, "6mo")
            px_cols[ccy] = s if sign > 0 else (1.0 / s)
        prices = pd.DataFrame(px_cols).sort_index().dropna().tail(lookback_days + 5)

        fred_map = {
            "USD": "DFF", "EUR": "IR3TIB01EZM156N", "JPY": "IR3TIB01JPM156N", "AUD": "IR3TIB01AUM156N",
            "NZD": "IR3TIB01NZM156N", "CHF": "IR3TIB01CHM156N", "MXN": "IR3TIB01MXM156N",
            "BRL": "IRSTCI01BRM156N", "ZAR": "IR3TIB01ZAM156N", "PLN": "IR3TIB01PLM156N", "KRW": "IR3TIB01KRM156N",
        }
        r_df = pd.DataFrame({k: self._fetch_fred(v) for k, v in fred_map.items()}).sort_index().ffill()
        r_aligned = r_df.reindex(r_df.index.union(prices.index)).ffill().loc[prices.index]
        carry = r_aligned[list(tickers.keys())].sub(r_aligned["USD"], axis=0)
        return prices, carry, prices.iloc[-1]
