"""
Covariance Estimators:
  - 1-Factor Common Hub (USD for FX, BTC for Crypto) + Signed Theorem 6 Residual Shrinkage
  - Exact NumPy Ledoit-Wolf Identity Shrinkage (benchmark)
"""

import numpy as np


def nearest_psd(mat: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return (vecs * np.maximum(vals, eps)) @ vecs.T


def ledoit_wolf_identity(X: np.ndarray) -> tuple[np.ndarray, float]:
    t, n = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / max(t, 1)
    F = (np.trace(S) / n) * np.eye(n)
    delta2 = np.sum((S - F) ** 2)
    X2 = Xc ** 2
    beta2 = np.sum((X2.T @ X2) / max(t, 1) - S ** 2) / max(t, 1)
    sh = float(np.clip(beta2 / max(delta2, 1e-18), 0.0, 1.0))
    return (1.0 - sh) * S + sh * F, sh


def build_factor_signed_th6_covariance(
    R_win: np.ndarray,
    G_model_res: np.ndarray,
    shrinkage_delta: float = 0.267,
    factor_index: int | None = None,
) -> np.ndarray:
    """
    Constructs Sigma_FactorTh6 = (1 - delta) * S_sample + delta * F_target, where
    F_target = var(f) * beta * beta^T + diag(sig_res) * R_Th6_res * diag(sig_res).

    Parameters
    ----------
    R_win : (W, N) rolling return window
    G_model_res : (N, N) Signed Theorem 6 correlation matrix calibrated on factor-neutral residuals
    shrinkage_delta : shrinkage weight toward the structured target
    factor_index : None -> equal-weighted market mean (e.g. USD basket for FX);
                   int  -> specific hub asset column (e.g. 0 for BTC in Crypto)
    """
    W, N = R_win.shape
    S_sample = np.cov(R_win, rowvar=False, ddof=1)
    R_raw = np.asarray(G_model_res, dtype=float) * 1.5
    np.fill_diagonal(R_raw, 1.0)
    R_th6_res = nearest_psd(R_raw, eps=0.05)

    f = np.mean(R_win, axis=1) if factor_index is None else R_win[:, factor_index]
    var_f = float(np.var(f, ddof=1))
    if var_f > 1e-12:
        fc = f - np.mean(f)
        Rc = R_win - np.mean(R_win, axis=0, keepdims=True)
        beta = (Rc.T @ fc) / ((W - 1) * var_f)
        E_win = Rc - np.outer(fc, beta)
        res_vols = np.sqrt(np.maximum(np.var(E_win, axis=0, ddof=1), 1e-12))
        F_target = var_f * np.outer(beta, beta) + R_th6_res * np.outer(res_vols, res_vols)
    else:
        vols = np.sqrt(np.maximum(np.diag(S_sample), 1e-12))
        F_target = R_th6_res * np.outer(vols, vols)

    cov = (1.0 - shrinkage_delta) * S_sample + shrinkage_delta * F_target
    return nearest_psd(cov, eps=1e-8)
