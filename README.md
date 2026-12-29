# Signed Theorem 6 — Factor-Neutral Network Risk & Cross-Market Paper-Trading Engine

Automated, zero-cost **live out-of-sample (OOS) paper-trading engine** built on a sole-authored statistical mechanics framework (*Signed Theorem 6*, exact $\binom{n}{2}$ stationary correlation solver for collective group-flip Potts dynamics on quenched directed networks — Zenodo DOI: `https://doi.org/10.5281/zenodo.25220090`).

Every 4 hours, GitHub Actions fetches closed **Hyperliquid perpetuals** candles and real hourly funding rates, updates positions with **ex-ante risk controls**, and commits `data/paper_ledger_*.csv` back to this repository — creating a timestamped, tamper-evident forward track record with zero look-ahead bias.

---

## Core Architecture

- **`src/signed_th6_quant/core/`**
  - `signed_potts.py` — Signed Theorem 6 exact $\binom{n}{2}$ linear system for stationary correlations $G_{jl}$ and drift operator $(W_K - I)$.
  - `calibrator.py` — $K=3$ deadzone spin encoding, EWMA Potts moments, and lagged MAP calibration (cached weekly on 4h bars).
  - `factor_cov.py` — `Factor_Th6`: 1-Factor common hub (BTC for Crypto; USD basket for FX) + Signed Theorem 6 residual covariance shrinkage.
- **`src/signed_th6_quant/strategy/`**
  - `signals.py` — Equal-Risk Parity blend of Network Drift Reversal (persistent signal-space L1 no-trade band) + Carry / Funding Rate MVO under `Factor_Th6`.
  - `risk_overlay.py` — Ex-ante protections: Bad-Tick Kill-Switch, Volatility Floor (`35%` ann for Crypto), Single-Asset Concentration Cap (`15%` Top-15 / `25%` Top-6), proportional Drawdown Brake, and Min-Notional filter. *(Reactive intraday wick stop-losses are intentionally excluded after ablation showed they triggered 254x/year and destroyed expectancy.)*
- **`src/signed_th6_quant/adapters/`**
  - `crypto_adapter.py` — **Hyperliquid Public Info API** (`https://api.hyperliquid.xyz/info`), no API key, works globally on US GitHub Actions runners. Supports `top15` (default for Paper OOS) and `top6` (`$100` live capital compatible), `4h` or `1d`.
  - `fx_adapter.py` — 10-pair G10/EM FX adapter (Yahoo Finance + FRED policy rates).
- **`.github/workflows/paper_trade_4h.yml`** — Cron `5 */4 * * *` (every 4h UTC) that executes one step and auto-commits `data/`.

---

## Summary of Verified Walk-Forward Research Results

| Study / Universe | Period & Execution | Sharpe | MaxDD | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **FX Pure GMV (10-pair)** | 16.7 yrs (`2010–2026`, excl. 2d SNB 2015) | — | — | `Old_Th6` OOS vol `5.67%` vs Ledoit–Wolf `5.81%` (**DM `t = -3.61`**) |
| **FX 2-Alpha Risk-Parity (12% Vol)** | 16.7 yrs (`2010–2026`, All-In Net) | **`+1.56`** | `29.6%` | `Factor_Th6` after scrubbing 3 Yahoo `ZAR=X` bad ticks |
| **Crypto Top-6 (`4h`, `x1`)** | 1 yr (`2025-12–2026-12`, HL real funding) | **`+1.06`** (2bp) / `+0.48` (5bp) | `13.7%` / `15.1%` | `+14.5%` net (`2bp`); survives May 30 BNB `+10.8σ` jump (`+0.5%`) |
| **Crypto Top-15 (`4h`, `x1`)** | 1 yr (`2025-12–2026-12`, HL real funding) | **`+2.13`** (2bp) / **`+1.49`** (5bp) | `14.4%` / `16.6%` | `+41.8%` net (`2bp`, H1 `+3.07` / H2 `+1.37`); **`+27.3%` at Taker 5bp** |

> **Honest Limitations:** Backtest results are NOT live performance. Real-world mid-cap slippage, queue position on Post-Only Maker orders, and out-of-sample alpha decay will reduce realized Sharpe relative to the 1-year `2026` walk-forward benchmark. Treat Taker `5 bps` (`Sharpe ~1.5` on Top-15) as a conservative ceiling when evaluating the forward GitHub Actions paper ledger.

---

## 5-Minute GitHub Deployment ($0/month)

1. Create a **public** GitHub repository (public gives unlimited free Actions minutes and a verifiable CV link) and push this folder:
   ```bash
   git init && git add . && git commit -m "init: signed_th6_quant v1.0"
   git branch -M main
   git remote add origin https://github.com/<USERNAME>/<REPO>.git
   git push -u origin main
   ```
2. In GitHub: **Settings → Actions → General → Workflow permissions → Read and write permissions → Save**.
3. *(Optional Telegram alerts)* Create a bot with `@BotFather`, get your chat ID, and add two secrets under **Settings → Secrets and variables → Actions**:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
4. Open the **Actions** tab, select **Live 4h Paper Trade (Crypto Top-15, Hyperliquid)**, and click **Run workflow** once to initialize `data/paper_ledger_crypto_top15_4h.csv`. After that, it runs automatically every 4 hours (`00:05, 04:05, 08:05, 12:05, 16:05, 20:05 UTC`).

---

## Local Verification

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 run_daily_paper.py --market crypto --universe top15 --interval 4h --demo-sim
```

## Reference

- Pham Le Dat Nguyen (2026). *Collective group-flip spin dynamics on quenched directed networks*. Zenodo DOI: `https://doi.org/10.5281/zenodo.25220090`.
