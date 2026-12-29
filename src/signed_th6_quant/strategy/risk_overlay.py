"""
Production Risk Overlay (Ex-Ante Controls — No Reactive Wick Stop-Loss):
  1. Data Sanity Kill-Switch (blocks trading on single-bar bad ticks / NaNs)
  2. Single-Asset Concentration Cap (guards against +10 sigma idiosyncratic jumps)
  3. Proportional Drawdown Brake (scales trigger with target_vol)
  4. Gross Leverage Cap & Min-Notional Filter (crucial for small $100 accounts)
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class RiskConfig:
    max_single_day_abs_ret: float = 0.15
    max_gross_leverage: float = 3.0
    single_asset_cap_frac: float = 1.0    # e.g. 0.15 for Top-15, 0.25 for Top-6
    dd_brake_trigger: float = 0.15        # scaled proportionally to target_vol
    dd_brake_multiplier: float = 0.50
    min_order_notional_usd: float = 5.0


def check_data_sanity(latest_returns: np.ndarray, cfg: RiskConfig) -> tuple[bool, str]:
    if np.any(~np.isfinite(latest_returns)):
        return False, "KILL-SWITCH: NaN/Inf detected in latest returns."
    max_move = float(np.max(np.abs(latest_returns)))
    if max_move > cfg.max_single_day_abs_ret:
        return False, f"KILL-SWITCH: Extreme move {max_move*100:.1f}% exceeds guard {cfg.max_single_day_abs_ret*100:.1f}%."
    return True, "OK"


def apply_risk_overlay(
    target_weights: np.ndarray,
    current_weights: np.ndarray,
    equity_usd: float,
    peak_equity_usd: float,
    cfg: RiskConfig,
) -> tuple[np.ndarray, dict]:
    w = np.asarray(target_weights, dtype=float).copy()

    # 1. Ex-ante single-asset concentration cap
    gross = float(np.sum(np.abs(w)))
    if gross > 1e-9 and cfg.single_asset_cap_frac < 1.0:
        cap = cfg.single_asset_cap_frac * max(gross, 0.5)
        w = np.clip(w, -cap, cap)

    # 2. Drawdown brake
    dd = max(0.0, 1.0 - (equity_usd / max(peak_equity_usd, 1e-9)))
    brake_active = dd >= cfg.dd_brake_trigger
    if brake_active:
        w *= cfg.dd_brake_multiplier

    # 3. Gross leverage cap
    gross = float(np.sum(np.abs(w)))
    if gross > cfg.max_gross_leverage:
        w *= (cfg.max_gross_leverage / gross)

    # 4. Min-notional filter: suppress tiny delta trades below exchange minimum
    delta_usd = np.abs(w - current_weights) * equity_usd
    final_w = np.where(delta_usd < cfg.min_order_notional_usd, current_weights, w)

    meta = {
        "drawdown_pct": dd * 100.0,
        "dd_brake_active": brake_active,
        "gross_leverage": float(np.sum(np.abs(final_w))),
        "n_trades_suppressed_min_notional": int(
            np.sum((delta_usd > 1e-6) & (delta_usd < cfg.min_order_notional_usd))
        ),
    }
    return final_w, meta
