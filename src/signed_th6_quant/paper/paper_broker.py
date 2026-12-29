"""
Virtual Paper Broker & CSV Ledger:
Marks existing positions to market, accrues daily Carry/Funding, deducts Maker/Spread fees,
and logs every daily paper session to CSV for auditable live track record.
"""

import csv
from pathlib import Path
import numpy as np


class PaperBroker:
    def __init__(self, ledger_path: str | Path):
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def settle_and_rebalance(
        self,
        date_str: str,
        symbols: list[str],
        prev_weights: np.ndarray,
        target_weights: np.ndarray,
        prev_prices: np.ndarray | None,
        curr_prices: np.ndarray,
        carry_ann_pct: np.ndarray,
        fee_bps: np.ndarray,
        equity_usd: float,
        periods_per_year: float = 252.0,
        risk_meta: dict | None = None,
    ) -> dict:
        if prev_prices is None or len(prev_prices) != len(curr_prices):
            spot_pnl_usd = 0.0
            carry_pnl_usd = 0.0
        else:
            rets = (curr_prices / np.maximum(prev_prices, 1e-12)) - 1.0
            spot_pnl_usd = float(equity_usd * np.sum(prev_weights * rets))
            carry_pnl_usd = float(equity_usd * np.sum(prev_weights * (carry_ann_pct / 100.0) / periods_per_year))

        dw = np.abs(target_weights - prev_weights)
        fee_usd = float(equity_usd * np.sum(dw * (fee_bps / 10000.0)))
        net_pnl_usd = spot_pnl_usd + carry_pnl_usd - fee_usd
        new_equity = max(0.01, equity_usd + net_pnl_usd)

        row = {
            "date": date_str,
            "equity_usd": round(new_equity, 4),
            "daily_net_pnl_usd": round(net_pnl_usd, 4),
            "daily_ret_pct": round((net_pnl_usd / max(equity_usd, 1e-9)) * 100.0, 4),
            "spot_pnl_usd": round(spot_pnl_usd, 4),
            "carry_pnl_usd": round(carry_pnl_usd, 4),
            "fee_usd": round(fee_usd, 4),
            "turnover": round(float(np.sum(dw)), 4),
            "gross_lev": round(float(np.sum(np.abs(target_weights))), 4),
            "dd_pct": round((risk_meta or {}).get("drawdown_pct", 0.0), 2),
            "brake": int((risk_meta or {}).get("dd_brake_active", False)),
            "weights": "|".join(f"{s}:{w:+.2f}" for s, w in zip(symbols, target_weights)),
        }

        write_header = not self.ledger_path.exists()
        with self.ledger_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        return row
