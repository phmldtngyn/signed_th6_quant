"""
Signed Theorem 6 Paper-Trading Engine (v1.0 — GitHub Actions Ready).

Usage examples:
  # Default CV OOS Track Record (Crypto Top-15, 4h Hyperliquid, $1000 paper, $0 min-notional)
  python3 run_daily_paper.py --market crypto --universe top15 --interval 4h --capital 1000 --min-notional 0

  # $100 Student Budget Compatibility (Crypto Top-6, 4h Hyperliquid, $5 min-notional)
  python3 run_daily_paper.py --market crypto --universe top6 --interval 4h --capital 100 --min-notional 5

  # Daily FX 10-Pair Benchmark (Yahoo + FRED real rates)
  python3 run_daily_paper.py --market fx --capital 10000 --min-notional 0

  # Offline 30-step dry-run test
  python3 run_daily_paper.py --market crypto --universe top15 --interval 4h --demo-sim
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from signed_th6_quant.core.signed_potts import SignedPottsNetworkEngine
from signed_th6_quant.core.calibrator import (
    encode_k3_deadzone,
    states_to_simplex_vectors,
    empirical_potts_moments,
    SignedPottsCalibrator,
)
from signed_th6_quant.core.factor_cov import build_factor_signed_th6_covariance
from signed_th6_quant.strategy.signals import (
    compute_network_reversal_weights,
    compute_carry_signal,
    mvo_vol_targeted_weights,
)
from signed_th6_quant.strategy.risk_overlay import RiskConfig, check_data_sanity, apply_risk_overlay
from signed_th6_quant.adapters.fx_adapter import FXAdapter
from signed_th6_quant.adapters.crypto_adapter import CryptoAdapter
from signed_th6_quant.paper.state_store import StateStore
from signed_th6_quant.paper.paper_broker import PaperBroker
from signed_th6_quant.paper.notifier import send_telegram


def _format_bar_ts(ts: pd.Timestamp, bar_freq: str) -> str:
    if bar_freq == "4h":
        return ts.strftime("%Y-%m-%d %H:%M")
    return ts.strftime("%Y-%m-%d")


def step_engine(
    prices_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    uni,
    state: dict,
    broker: PaperBroker,
    target_vol: float = 0.22,
    max_gross_lev: float = 3.0,
    min_notional: float = 0.0,
    disable_dd_brake: bool = False,
) -> dict:
    rets_df = np.log(prices_df / prices_df.shift(1)).dropna()
    date_str = _format_bar_ts(rets_df.index[-1], uni.bar_freq)
    if state.get("last_date") == date_str:
        print(f"[Skip] Already processed bar {date_str}.")
        return state

    dd_trigger = 9.99 if disable_dd_brake else max(0.15, 0.70 * target_vol)
    risk_cfg = RiskConfig(
        max_single_day_abs_ret=uni.max_single_day_abs_ret,
        max_gross_leverage=max_gross_lev,
        single_asset_cap_frac=uni.single_asset_cap_frac,
        dd_brake_trigger=dd_trigger,
        min_order_notional_usd=min_notional,
    )
    ok, msg = check_data_sanity(rets_df.iloc[-1].values, risk_cfg)
    if not ok:
        print(msg)
        send_telegram(f"[{uni.name}] {msg}")
        return state

    if uni.factor_index is None:
        res_df = rets_df.sub(rets_df.mean(axis=1), axis=0)
    else:
        hub = rets_df.iloc[:, uni.factor_index]
        res_df = rets_df.sub(hub, axis=0)

    states_raw, z_raw = encode_k3_deadzone(rets_df, vol_span=uni.vol_span, deadzone_c=0.43)
    states_res, _ = encode_k3_deadzone(res_df.loc[z_raw.index], vol_span=uni.vol_span, deadzone_c=0.43)
    V_raw = states_to_simplex_vectors(states_raw, K=3)
    V_res = states_to_simplex_vectors(states_res, K=3)

    engine = SignedPottsNetworkEngine(uni.B_pos, uni.B_neg, K=3, eps=0.08)
    cal = SignedPottsCalibrator(engine, w_prior=uni.w_prior, lambda_lag=0.20, lambda_reg=0.05)

    cov_window = min(uni.cov_window, len(rets_df))
    R_win = rets_df.tail(cov_window).values
    vols = np.sqrt(np.maximum(np.var(R_win, axis=0, ddof=1), 1e-12))

    # Ex-ante Volatility Floor (guards against volatility-coil blow-ups)
    if uni.vol_floor_ann > 0.0:
        vols = np.maximum(vols, uni.vol_floor_ann / np.sqrt(uni.periods_per_year))

    # Weekly Potts network re-calibration cache (keeps GitHub Actions fast & stable)
    step_count = int(state.get("step_count", 0))
    need_calib = (
        step_count % max(uni.calib_interval_steps, 1) == 0
        or "last_G_res" not in state
        or state["last_G_res"] is None
    )
    ewma_decay = 0.96 if uni.bar_freq == "4h" else 0.95
    if need_calib:
        G_e, C1_e = empirical_potts_moments(V_raw[-cov_window:], ewma_decay=ewma_decay)
        fit_raw = cal.fit_window(G_e, C1_e, init_w=np.array(state["last_w_raw"]), init_alpha=state["last_alpha_raw"])
        G_er, C1_er = empirical_potts_moments(V_res[-cov_window:], ewma_decay=ewma_decay)
        fit_res = cal.fit_window(G_er, C1_er, init_w=np.array(state["last_w_res"]), init_alpha=state["last_alpha_res"])
        w_raw, alpha_raw = fit_raw["w_hat"], float(fit_raw["alpha_hat"])
        w_res, alpha_res = fit_res["w_hat"], float(fit_res["alpha_hat"])
        G_res = fit_res["G_model"]
        calib_tag = "REFIT"
    else:
        w_raw = np.array(state["last_w_raw"])
        alpha_raw = float(state["last_alpha_raw"])
        w_res = np.array(state["last_w_res"])
        alpha_res = float(state["last_alpha_res"])
        G_res = np.array(state["last_G_res"])
        calib_tag = "CACHE"

    cov_fac_th6 = build_factor_signed_th6_covariance(
        R_win, G_res, shrinkage_delta=12.0 / cov_window, factor_index=uni.factor_index
    )

    # Alpha 1: Network Drift Reversal with persistent L1 No-Trade Band
    drift = engine.drift_operator(w_raw, alpha_raw)
    w_rev, new_rev_sig = compute_network_reversal_weights(
        drift,
        states_raw[-1],
        vols,
        np.array(state["rev_sig_state"]),
        uni.rev_active_mask,
        l1_band=uni.l1_band,
        target_ann_vol=0.10,
        periods_per_year=uni.periods_per_year,
    )

    # Alpha 2: Carry / Funding Rate MVO under Factor_Th6
    c_bars = max(int(uni.carry_smooth_bars), 1)
    c_smooth = carry_df.tail(c_bars).mean(axis=0).values
    mu_carry = compute_carry_signal(c_smooth, alpha_raw)
    w_carry_tgt = mvo_vol_targeted_weights(
        mu_carry, cov_fac_th6, target_ann_vol=0.10, max_gross_lev=max_gross_lev, periods_per_year=uni.periods_per_year
    )
    gamma = uni.gamma_carry
    new_carry_w = (1.0 - gamma) * np.array(state["carry_weights"]) + gamma * w_carry_tgt

    # Equal-Risk Parity blend scaled to target_vol
    raw_blend = 0.85 * (target_vol / 0.12) * (w_rev + new_carry_w)
    cur_w = np.array(state["current_weights"])
    final_w, risk_meta = apply_risk_overlay(
        raw_blend, cur_w, state["equity_usd"], state["peak_equity_usd"], risk_cfg
    )

    prev_px = None if state["last_prices"] is None else np.array(state["last_prices"])
    curr_px = prices_df.iloc[-1].values
    row = broker.settle_and_rebalance(
        date_str=date_str,
        symbols=uni.symbols,
        prev_weights=cur_w,
        target_weights=final_w,
        prev_prices=prev_px,
        curr_prices=curr_px,
        carry_ann_pct=carry_df.iloc[-1].values,
        fee_bps=uni.fee_bps,
        equity_usd=state["equity_usd"],
        periods_per_year=uni.periods_per_year,
        risk_meta=risk_meta,
    )

    state.update({
        "step_count": step_count + 1,
        "last_date": date_str,
        "equity_usd": row["equity_usd"],
        "peak_equity_usd": max(state["peak_equity_usd"], row["equity_usd"]),
        "current_weights": [float(x) for x in final_w],
        "last_prices": [float(x) for x in curr_px],
        "rev_sig_state": [float(x) for x in new_rev_sig],
        "carry_weights": [float(x) for x in new_carry_w],
        "last_w_raw": [float(x) for x in w_raw],
        "last_alpha_raw": float(alpha_raw),
        "last_w_res": [float(x) for x in w_res],
        "last_alpha_res": float(alpha_res),
        "last_G_res": G_res.tolist(),
    })
    summary = (
        f"[{uni.name}] {date_str} ({calib_tag}) | Eq: ${row['equity_usd']:.2f} ({row['daily_ret_pct']:+.2f}%) | "
        f"Lev: {row['gross_lev']:.2f}x | DD: {row['dd_pct']:.1f}% | Alpha: {alpha_raw:.2f}"
    )
    print(summary)
    send_telegram(summary)
    return state


def main():
    parser = argparse.ArgumentParser(description="Signed Theorem 6 Paper Trading Engine (v1.0)")
    parser.add_argument("--market", choices=["crypto", "fx"], default="crypto")
    parser.add_argument("--universe", choices=["top15", "top6"], default="top15")
    parser.add_argument("--interval", choices=["4h", "1d"], default="4h")
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--target-vol", type=float, default=0.22)
    parser.add_argument("--max-lev", type=float, default=3.0)
    parser.add_argument("--min-notional", type=float, default=0.0)
    parser.add_argument("--no-dd-brake", action="store_true")
    parser.add_argument("--demo-sim", action="store_true", help="Run offline synthetic dry-run")
    args = parser.parse_args()

    adapter = (
        CryptoAdapter(universe_size=args.universe, interval=args.interval)
        if args.market == "crypto"
        else FXAdapter()
    )
    uni = adapter.get_universe()
    data_dir = Path("data")
    store = StateStore(data_dir / f"paper_state_{uni.name}.json")
    broker = PaperBroker(data_dir / f"paper_ledger_{uni.name}.csv")

    if args.demo_sim:
        rng = np.random.default_rng(42)
        n = len(uni.symbols)
        periods = 120
        freq = "4h" if uni.bar_freq == "4h" else "B"
        dates = pd.date_range("2026-01-01", periods=periods, freq=freq)
        factor = rng.normal(0, 0.008, size=(periods, 1))
        rets = factor * rng.uniform(0.6, 1.3, size=(1, n)) + rng.normal(0, 0.007, size=(periods, n))
        prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=uni.symbols)
        carry = pd.DataFrame(rng.uniform(-10.0, 20.0, size=(periods, n)), index=dates, columns=uni.symbols)
        state = store.load(n, int(np.sum(uni.rev_active_mask)), args.capital, uni.w_prior)
        for i in range(90, periods):
            state = step_engine(
                prices.iloc[: i + 1], carry.iloc[: i + 1], uni, state, broker,
                target_vol=args.target_vol, max_gross_lev=args.max_lev,
                min_notional=args.min_notional, disable_dd_brake=args.no_dd_brake,
            )
        store.save(state)
        print(f"Demo simulation complete. Final Paper Equity: ${state['equity_usd']:.2f}")
        return

    lookback = 35 if uni.bar_freq == "4h" else 110
    prices_df, carry_df, _ = adapter.fetch_history(lookback_days=lookback)
    state = store.load(len(uni.symbols), int(np.sum(uni.rev_active_mask)), args.capital, uni.w_prior)
    state = step_engine(
        prices_df, carry_df, uni, state, broker,
        target_vol=args.target_vol, max_gross_lev=args.max_lev,
        min_notional=args.min_notional, disable_dd_brake=args.no_dd_brake,
    )
    store.save(state)


if __name__ == "__main__":
    main()
