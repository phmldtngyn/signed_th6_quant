"""Persistent JSON state manager so GitHub Actions/VPS restarts preserve L1 bands & equity peak."""

import json
from pathlib import Path
import numpy as np


class StateStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self, n_assets: int, n_rev: int, initial_capital: float, w_prior: np.ndarray) -> dict:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data
        return {
            "step_count": 0,
            "last_date": None,
            "equity_usd": float(initial_capital),
            "peak_equity_usd": float(initial_capital),
            "current_weights": [0.0] * n_assets,
            "last_prices": None,
            "rev_sig_state": [0.0] * n_rev,
            "carry_weights": [0.0] * n_assets,
            "last_w_raw": [float(x) for x in w_prior],
            "last_alpha_raw": 0.35,
            "last_w_res": [float(x) for x in w_prior],
            "last_alpha_res": 0.35,
        }

    def save(self, state: dict) -> None:
        self.path.write_text(json.dumps(state, indent=2), encoding="utf-8")
