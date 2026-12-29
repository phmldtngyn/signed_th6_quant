import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from signed_th6_quant.core.signed_potts import SignedPottsNetworkEngine
from signed_th6_quant.core.factor_cov import build_factor_signed_th6_covariance
from signed_th6_quant.adapters.crypto_adapter import CryptoAdapter
from signed_th6_quant.adapters.fx_adapter import FXAdapter
from signed_th6_quant.strategy.risk_overlay import RiskConfig, apply_risk_overlay
from signed_th6_quant.paper.state_store import StateStore
from signed_th6_quant.paper.paper_broker import PaperBroker
from run_daily_paper import step_engine


class TestSignedTh6QuantV1(unittest.TestCase):
    def test_signed_potts_and_factor_cov_psd(self):
        uni = CryptoAdapter(universe_size="top6", interval="4h").get_universe()
        eng = SignedPottsNetworkEngine(uni.B_pos, uni.B_neg, K=3, eps=0.08)
        G = eng.solve_exact_correlations(uni.w_prior, alpha=0.4)
        self.assertEqual(G.shape, (6, 6))
        rng = np.random.default_rng(7)
        R = rng.normal(0, 0.01, size=(60, 6))
        cov = build_factor_signed_th6_covariance(R, G, shrinkage_delta=0.2, factor_index=0)
        eigs = np.linalg.eigvalsh(cov)
        self.assertGreater(float(eigs.min()), 0.0)

    def test_single_asset_cap_overlay(self):
        cfg = RiskConfig(max_gross_leverage=3.0, single_asset_cap_frac=0.15, dd_brake_trigger=0.15, min_order_notional_usd=0.0)
        raw_w = np.array([0.8, -0.5, 0.1, 0.1, 0.1, 0.1])
        cur_w = np.zeros(6)
        final_w, meta = apply_risk_overlay(raw_w, cur_w, 1000.0, 1000.0, cfg)
        cap = 0.15 * max(float(np.sum(np.abs(raw_w))), 0.5)
        self.assertLessEqual(float(np.max(np.abs(final_w))), cap + 1e-9)
        self.assertFalse(meta["dd_brake_active"])

    def test_top15_4h_weekly_cache_and_persistence(self):
        uni = CryptoAdapter(universe_size="top15", interval="4h").get_universe()
        self.assertEqual(len(uni.symbols), 15)
        self.assertEqual(uni.calib_interval_steps, 42)
        self.assertAlmostEqual(uni.vol_floor_ann, 0.35)
        self.assertAlmostEqual(uni.single_asset_cap_frac, 0.15)
        rng = np.random.default_rng(11)
        dates = pd.date_range("2026-01-01", periods=95, freq="4h")
        rets = rng.normal(0, 0.009, size=(95, 15))
        prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=uni.symbols)
        carry = pd.DataFrame(rng.uniform(-10.0, 18.0, size=(95, 15)), index=dates, columns=uni.symbols)
        with tempfile.TemporaryDirectory() as td:
            store = StateStore(Path(td) / "state.json")
            broker = PaperBroker(Path(td) / "ledger.csv")
            state = store.load(15, int(np.sum(uni.rev_active_mask)), 1000.0, uni.w_prior)
            # Step 1 triggers REFIT, Step 2 uses CACHE
            state = step_engine(prices.iloc[:93], carry.iloc[:93], uni, state, broker)
            self.assertEqual(state["step_count"], 1)
            self.assertIn("last_G_res", state)
            state = step_engine(prices.iloc[:94], carry.iloc[:94], uni, state, broker)
            self.assertEqual(state["step_count"], 2)
            store.save(state)
            reloaded = store.load(15, int(np.sum(uni.rev_active_mask)), 1000.0, uni.w_prior)
            self.assertEqual(reloaded["step_count"], 2)
            self.assertTrue((Path(td) / "ledger.csv").exists())

    def test_fx_adapter_config(self):
        uni = FXAdapter().get_universe()
        self.assertEqual(len(uni.symbols), 10)
        self.assertIsNone(uni.factor_index)
        self.assertEqual(uni.bar_freq, "1d")


if __name__ == "__main__":
    unittest.main()
