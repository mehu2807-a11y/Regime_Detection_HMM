# Structured Credit Regime Detection with a Gaussian HMM

## 1. Problem
Credit markets alternate between calm "risk-on" periods and stressed "risk-off" periods, and knowing which regime the market is in — and how persistent that regime tends to be — matters for pricing, hedging, and risk management in structured credit; this project detects those regimes unsupervised from a credit-spread proxy and volatility data using a 2-state Gaussian Hidden Markov Model.

## 2. Data
All data comes from **Yahoo Finance** (`yfinance`), no API key required:
- `HYG` — iShares iBoxx High Yield Corporate Bond ETF
- `LQD` — iShares iBoxx Investment Grade Corporate Bond ETF
- `IEF` — iShares 7-10 Year Treasury Bond ETF (the benchmark)
- `^GSPC` — S&P 500 index, used only for the equity-volatility feature

**This is a proxy, not the real ICE BofA OAS index.** The "spread level" fed into the model is the price ratio `IEF / HYG` (and `IEF / LQD` for IG) — it rises when corporate bonds underperform Treasuries, which happens during credit stress, so it moves in a similar direction and with similar timing to true OAS. It is **not in basis points** and won't match the real index's magnitude or sensitivity.

Date range: 2007-01-01 to 2024-12-31 (daily). `HYG` launched in April 2007, so this misses the dot-com aftermath that the original FRED-based design covered, but still fully captures the 2008 GFC, the European debt crisis, the 2015-16 oil crash, COVID, and the 2022 rate shock.

## 3. Methodology
- **Model:** 2-state Gaussian HMM (`hmmlearn.GaussianHMM`, `covariance_type="full"`), states interpreted post-hoc as "risk-on" / "risk-off" based on which has the higher mean spread-proxy level.
- **Features** (standardized to zero mean / unit variance before fitting):
  1. HY spread proxy level (`IEF/HYG`) — the clearest regime signal, though non-stationary on its own.
  2. 5-day change in the spread proxy — captures regime-transition momentum.
  3. 21-day realized vol of daily spread-proxy changes — captures uncertainty/turbulence.
  4. 30-day annualized realized vol of S&P 500 log returns — a cross-asset fear gauge.
- Stationarity of each feature is checked with the Augmented Dickey-Fuller test before fitting.
- **Training:** Baum-Welch (EM) on 2007–2018 data; **evaluation:** out-of-sample decoding on 2019–2024 (COVID, 2022 rate shock).
- **Decoding:** Viterbi algorithm produces the single most likely state sequence over the full history.

## 4. Results
See `outputs/regime_plot.png` for the HY spread proxy series colored by decoded regime, `outputs/transition_matrix.png` for the learned transition matrix heatmap, and `outputs/regime_stats.csv` for per-state summary statistics (mean spread proxy, mean 5-day change, mean vol, average episode length).

Crisis-window recall (fraction of days inside each window correctly labeled risk-off) and the overall false-positive rate are computed in the notebook (Step 6) — paste your numbers here once you've run it, e.g.:

| Crisis window | Recall |
|---|---|
| Lehman (Oct 2008 – Apr 2009) | _fill in_ |
| COVID (Mar 2020 – Jun 2020) | _fill in_ |
| Fed hiking (Mar 2022 – Oct 2022) | _fill in_ |

False positive rate (risk-off calls outside all three windows): _fill in_

## 5. Limitations
- **Proxy, not the real index:** the ETF price-ratio proxy tracks OAS *directionally* but isn't measured in basis points and won't have identical magnitude or sensitivity to the actual ICE BofA calculation. ETF prices are also affected by factors OAS isn't (fund flows, bid/ask spreads, NAV premiums/discounts).
- **Shorter history:** starts 2007 instead of 2000, missing the dot-com bust aftermath.
- **Gaussian emission assumption:** real credit-spread distributions are fat-tailed and skewed, not Gaussian; the model may under-react to extreme tail moves.
- **2-state simplification:** real markets likely have more than two regimes (e.g., calm / elevated / crisis); a 3-state model is a natural extension.
- **No online learning:** the model is fit once on historical data and does not update as new observations arrive; it would need periodic refitting or an online HMM variant for production use.

## Setup

```bash
git clone https://github.com/<your-username>/structured-credit-hmm.git
cd structured-credit-hmm
pip install -r requirements.txt
jupyter notebook notebooks/regime_detection.ipynb
```

Run **Kernel → Restart & Run All** before committing any changes to confirm the notebook is fully reproducible top to bottom.

## Repo structure
```
structured-credit-hmm/
├── data/               <- raw downloaded CSV (gitignored)
├── notebooks/
│   └── regime_detection.ipynb
├── src/
│   └── features.py
├── outputs/
│   ├── regime_plot.png
│   ├── transition_matrix.png
│   └── regime_stats.csv
├── requirements.txt
├── .gitignore
└── README.md
```
