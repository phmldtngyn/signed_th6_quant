"""
K=3 Dead-Zone Encoder, EWMA Potts Moments, and L-BFGS-B Inverse Calibrator.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .signed_potts import SignedPottsNetworkEngine


def encode_k3_deadzone(
    returns_df: pd.DataFrame,
    vol_span: int = 30,
    deadzone_c: float = 0.43,
    vol_floor: float = 1e-4,
):
    ewma_vol = returns_df.ewm(span=vol_span, min_periods=max(10, vol_span // 3)).std()
    eff_vol = ewma_vol.clip(lower=vol_floor)
    z = (returns_df / eff_vol).dropna()
    vals = z.values
    states = np.ones(vals.shape, dtype=int)  # 1 = Neutral
    states[vals < -deadzone_c] = 0           # 0 = Down
    states[vals > deadzone_c] = 2            # 2 = Up
    return states, z


def states_to_simplex_vectors(states: np.ndarray, K: int = 3) -> np.ndarray:
    """Maps discrete Potts states {0..K-1} to centered simplex vectors V with E[V.V]= (K-1)/K."""
    T, n = states.shape
    eye = np.eye(K) - (1.0 / K)
    return eye[states]  # shape (T, n, K)


def empirical_potts_moments(V_win: np.ndarray, ewma_decay: float = 0.95):
    T = V_win.shape[0]
    weights = ewma_decay ** np.arange(T - 1, -1, -1)
    weights /= np.sum(weights)
    # Contemporaneous G_emp[j, l] = sum_t w_t <V_{t,j}, V_{t,l}>
    G_emp = np.einsum("t,tjk,tlk->jl", weights, V_win, V_win)
    # Lag-1 C1_emp[j, l] = sum_t w_t <V_{t,j}, V_{t-1,l}>
    w1 = weights[1:] / np.sum(weights[1:])
    C1_emp = np.einsum("t,tjk,tlk->jl", w1, V_win[1:], V_win[:-1])
    return G_emp, C1_emp


class SignedPottsCalibrator:
    def __init__(
        self,
        engine: SignedPottsNetworkEngine,
        w_prior: np.ndarray | None = None,
        lambda_lag: float = 0.20,
        lambda_reg: float = 0.05,
    ):
        self.engine = engine
        self.n = engine.n
        self.w_prior = np.ones(self.n) / self.n if w_prior is None else np.asarray(w_prior, dtype=float)
        self.w_prior = self.w_prior / np.sum(self.w_prior)
        self.lambda_lag = float(lambda_lag)
        self.lambda_reg = float(lambda_reg)
        self._tri = np.triu_indices(self.n, k=1)

    def fit_window(
        self,
        G_emp: np.ndarray,
        C1_emp: np.ndarray,
        init_w: np.ndarray | None = None,
        init_alpha: float = 0.35,
    ) -> dict:
        w0 = self.w_prior.copy() if init_w is None else np.asarray(init_w, dtype=float)
        x0 = np.concatenate([np.log(np.maximum(w0, 1e-4)), [float(np.clip(init_alpha, 0.05, 0.90))]])
        bounds = [(-6.0, 2.0)] * self.n + [(0.05, 0.92)]

        def loss(x):
            logits = x[: self.n]
            logits = logits - np.max(logits)
            w = np.exp(logits)
            w /= np.sum(w)
            alpha = float(x[self.n])

            G_mod = self.engine.solve_exact_correlations(w, alpha)
            err_g = float(np.mean((G_mod[self._tri] - G_emp[self._tri]) ** 2))
            W_K = self.engine.relaxation_operator(w, alpha)
            C1_mod = W_K @ G_mod
            err_c1 = float(np.mean((C1_mod - C1_emp) ** 2))
            reg = float(np.sum((w - self.w_prior) ** 2))
            return err_g + self.lambda_lag * err_c1 + self.lambda_reg * reg

        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
        logits = res.x[: self.n]
        logits -= np.max(logits)
        w_hat = np.exp(logits)
        w_hat /= np.sum(w_hat)
        alpha_hat = float(res.x[self.n])
        G_model = self.engine.solve_exact_correlations(w_hat, alpha_hat)
        return {
            "w_hat": w_hat,
            "alpha_hat": alpha_hat,
            "G_model": G_model,
            "loss": float(res.fun),
        }
