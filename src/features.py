"""
Feature engineering functions for credit regime detection.

Mirrors the feature computation done inline in notebooks/regime_detection.ipynb,
factored out so it can be imported/tested independently.

Data source: yfinance bond ETF prices (HYG, LQD, IEF) used as a proxy for
credit OAS spreads -- see README.md "Limitations" for what this proxy does
and doesn't capture relative to the real ICE BofA OAS index.
"""
import numpy as np
import pandas as pd


def build_spread_proxy(hyg: pd.Series, ief: pd.Series) -> pd.Series:
    """
    Build a credit-spread proxy from bond ETF prices.

    Ratio of the Treasury ETF (IEF) to the credit ETF (HYG, or LQD for IG)
    rises when credit bonds underperform Treasuries -- i.e. when credit
    stress increases -- mirroring the direction (though not the units) of
    a rising OAS.
    """
    return ief / hyg


def compute_features(level: pd.Series, spx: pd.Series) -> pd.DataFrame:
    """
    Build the 4 model features from a spread-proxy level series and an
    S&P 500 price series (already aligned to the same date index).

    Parameters
    ----------
    level : pd.Series
        Daily spread proxy (e.g. IEF/HYG), indexed by date.
    spx : pd.Series
        Daily S&P 500 closing price, indexed by the same dates.

    Returns
    -------
    pd.DataFrame with columns: level, chg_5d, vol_21d, spx_vol_30d
    """
    feat = pd.DataFrame(index=level.index)

    feat["level"] = level
    feat["chg_5d"] = level.diff(5)

    daily_chg = level.diff(1)
    feat["vol_21d"] = daily_chg.rolling(21).std()

    spx_logret = np.log(spx / spx.shift(1))
    feat["spx_vol_30d"] = spx_logret.rolling(30).std() * np.sqrt(252)

    return feat.dropna()


def standardize(feat: pd.DataFrame) -> pd.DataFrame:
    """Standardize each column to zero mean / unit variance."""
    z = (feat - feat.mean()) / feat.std()
    z.columns = [c + "_z" for c in z.columns]
    return z
