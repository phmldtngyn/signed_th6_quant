"""
Signed Block Voter / Anti-Voter Potts Network Engine (Signed Theorem 6).
Supports both positive co-movement (B_pos) and negative anti-coordination (B_neg)
edges while preserving exact linear second-order closure.
"""

import numpy as np


class SignedPottsNetworkEngine:
    def __init__(self, B_pos: np.ndarray, B_neg: np.ndarray, K: int = 3, eps: float = 0.08):
        self.B_pos = np.asarray(B_pos, dtype=float)
        self.B_neg = np.asarray(B_neg, dtype=float)
        if self.B_pos.shape != self.B_neg.shape or self.B_pos.ndim != 2:
            raise ValueError("B_pos and B_neg must be square matrices of identical shape.")
        self.n = self.B_pos.shape[0]
        self.K = int(K)
        self.eps = float(eps)

        # Enforce disjoint support & zero diagonal
        np.fill_diagonal(self.B_pos, 0.0)
        np.fill_diagonal(self.B_neg, 0.0)
        self.B_neg = np.where(self.B_pos > 0.0, 0.0, self.B_neg)
        self.B = self.B_pos + self.B_neg
        # Signed coupling S_kj = (1 - eps) * B_pos - (1 / (K - 1)) * B_neg
        self.S = (1.0 - self.eps) * self.B_pos - (1.0 / (self.K - 1.0)) * self.B_neg

        self.pairs = [(j, l) for j in range(self.n) for l in range(j + 1, self.n)]
        self.pair_idx = {p: idx for idx, p in enumerate(self.pairs)}

    def relaxation_operator(self, w: np.ndarray, alpha: float) -> np.ndarray:
        """Exact 1st-moment relaxation matrix W_K."""
        w = np.asarray(w, dtype=float)
        d_in = self.B.T @ w
        return np.eye(self.n) - alpha * np.diag(d_in) + alpha * (self.S.T @ np.diag(w))

    def drift_operator(self, w: np.ndarray, alpha: float) -> np.ndarray:
        """Zero-bias network drift operator (W_K - I) for mean-reversion/spillover."""
        return self.relaxation_operator(w, alpha) - np.eye(self.n)

    def solve_exact_correlations(self, w: np.ndarray, alpha: float) -> np.ndarray:
        """Solves the exact C(n,2) linear system for stationary Potts correlations G_jl."""
        w = np.asarray(w, dtype=float)
        m = len(self.pairs)
        A = np.zeros((m, m), dtype=float)
        rhs = np.zeros(m, dtype=float)

        for idx, (j, l) in enumerate(self.pairs):
            d_jl = np.dot(w, self.B[:, j] + self.B[:, l])
            A[idx, idx] = d_jl
            # Direct (k -> j) & (k -> l) cross-update source term
            rhs[idx] = np.dot(w, self.S[:, j] * self.S[:, l]) * alpha

            # Contributions from neighbors k of j and l
            for k in range(self.n):
                if k == j or k == l:
                    continue
                coeff = 0.0
                if self.B[k, j] > 0.0:
                    coeff += w[k] * self.S[k, j]
                if self.B[k, l] > 0.0:
                    coeff += w[k] * self.S[k, l]
                if abs(coeff) > 1e-12:
                    p1 = (min(k, l), max(k, l))
                    p2 = (min(k, j), max(k, j))
                    if self.B[k, j] > 0.0:
                        A[idx, self.pair_idx[p1]] -= w[k] * self.S[k, j]
                    if self.B[k, l] > 0.0:
                        A[idx, self.pair_idx[p2]] -= w[k] * self.S[k, l]

            # Direct j <-> l interaction
            direct = w[j] * self.S[j, l] + w[l] * self.S[l, j]
            rhs[idx] += direct * (1.0 - alpha)

        # Tikhonov safeguard for near-singular disconnected nodes
        g_vec = np.linalg.solve(A + 1e-7 * np.eye(m), rhs)
        G = np.eye(self.n) * ((self.K - 1.0) / self.K)
        for idx, (j, l) in enumerate(self.pairs):
            val = float(np.clip(g_vec[idx], -0.95, 0.95))
            G[j, l] = val
            G[l, j] = val
        return G
