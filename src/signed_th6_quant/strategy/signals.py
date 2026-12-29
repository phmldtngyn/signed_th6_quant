"""
Market-Agnostic Signal & Portfolio Construction:
  - Alpha 1: Network Drift Reversal (W_K - I) @ s_t with Signal-Space L1 No-Trade Band
  - Alpha 2: Carry / Funding Rate Differential (with contagion stress gate alpha_hat > 0.65)
  - Risk-Parity MVO blending scaled to target annualized volatility
"""

import numpy as np


def l1_notrade_step(cur_state: np.ndarray, target_sig: np.ndarray, band: float = 0.90) -> np.ndarray:
    diff = target_sig - cur_state
    step = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
    return cur_state + step


def mvo_vol_targeted_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    target_ann_vol: float = 0.10,
    max_gross_lev: float = 2.0,
    periods_per_year: float = 252.0,
) -> np.ndarray:
    n = len(mu)
    if np.linalg.norm(mu) < 1e-9:
        return np.zeros(n)
    cov_reg = cov + 1e-8 * np.eye(n)
    raw_w = np.linalg.solve(cov_reg, mu)
    port_var = float(raw_w @ cov_reg @ raw_w)
    if port_var <= 1e-14:
        return np.zeros(n)
    ex_ante_vol = np.sqrt(port_var * periods_per_year)
    w = raw_w * (target_ann_vol / ex_ante_vol)
    gross = float(np.sum(np.abs(w)))
    if gross > max_gross_lev:
        w *= (max_gross_lev / gross)
    return w


def compute_network_reversal_weights(
    drift_matrix: np.ndarray,
    states_t: np.ndarray,
    vols_daily: np.ndarray,
    prev_rev_sig_state: np.ndarray,
    active_mask: np.ndarray,
    l1_band: float = 0.90,
    target_ann_vol: float = 0.10,
    periods_per_year: float = 252.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Updates L1-banded reversal state strictly on active_mask assets and returns vol-scaled weights."""
    n = len(states_t)
    s_t = (np.asarray(states_t, dtype=float) - 1.0)
    raw_rev = drift_matrix @ s_t
    idx = np.where(active_mask)[0]

    sig = np.zeros(len(idx))
    if len(idx) > 1 and np.std(raw_rev[idx]) > 1e-9:
        vals = raw_rev[idx]
        sig = np.clip((vals - np.mean(vals)) / np.std(vals), -2.0, 2.0)

    new_state = l1_notrade_step(prev_rev_sig_state, sig, band=l1_band)
    w_full = np.zeros(n)
    if len(idx) > 0:
        ann_vols = np.maximum(vols_daily[idx] * np.sqrt(periods_per_year), 0.02)
        # Equal-vol sizing scaled so sleeve runs near target_ann_vol
        raw_alloc = new_state / ann_vols
        scale = target_ann_vol / max(np.sqrt(len(idx)), 1.0)
        w_full[idx] = raw_alloc * scale
    return w_full, new_state


def compute_carry_signal(
    carry_rates_ann_pct: np.ndarray,
    alpha_hat: float,
    stress_alpha_threshold: float = 0.65,
) -> np.ndarray:
    c = np.asarray(carry_rates_ann_pct, dtype=float)
    if np.std(c) < 1e-9:
        return np.zeros_like(c)
    mu = (c - np.mean(c)) / np.std(c)
    if alpha_hat > stress_alpha_threshold:
        mu *= 0.5
    return mu
