"""Abstract market adapter & universe configuration."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class UniverseConfig:
    name: str
    symbols: list[str]
    B_pos: np.ndarray
    B_neg: np.ndarray
    w_prior: np.ndarray
    rev_active_mask: np.ndarray    # True for assets where Network Reversal is enabled
    factor_index: int | None       # None = equal-weighted USD basket; int = hub asset (e.g. BTC=0)
    periods_per_year: float        # 252 for FX 1d, 365 for Crypto 1d, 2190 for Crypto 4h
    fee_bps: np.ndarray            # per-asset one-way spread/maker fee in bps
    max_single_day_abs_ret: float  # bad-tick kill-switch threshold per bar
    # Ex-ante structural protection & cadence defaults
    vol_floor_ann: float = 0.0
    single_asset_cap_frac: float = 1.0
    calib_interval_steps: int = 1
    l1_band: float = 0.90
    gamma_carry: float = 0.20
    vol_span: int = 30
    cov_window: int = 45
    carry_smooth_bars: int = 1
    bar_freq: str = "1d"           # "4h" or "1d"


class MarketDataAdapter(ABC):
    @abstractmethod
    def get_universe(self) -> UniverseConfig:
        ...

    @abstractmethod
    def fetch_history(self, lookback_days: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        Returns:
          - prices_df: DataFrame (index=UTC naive timestamp, columns=symbols) of close prices
          - carry_df:  DataFrame (index=UTC naive timestamp, columns=symbols) of annualized carry/funding (%)
          - latest_px: Series of most recent close/mark prices
        """
        ...
