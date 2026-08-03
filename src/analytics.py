"""Pair calculations, descriptive statistics, and portfolio metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def pair_calculations(
    prices: pd.DataFrame,
    long_ticker: str,
    short_ticker: str,
    initial_index: float = 100.0,
    rolling_window: int = 60,
) -> pd.DataFrame:
    """Return an auditable pair table with spread, ratio, returns, and correlation."""
    if long_ticker == short_ticker:
        raise ValueError("Long and short tickers must be different.")
    if not np.isfinite(initial_index) or initial_index <= 0:
        raise ValueError("Initial index must be positive.")
    if prices.empty:
        raise ValueError("At least one aligned pair-price observation is required.")
    try:
        long_price = prices[long_ticker].astype(float)
        short_price = prices[short_ticker].astype(float)
    except KeyError as exc:
        raise ValueError(f"Pair ticker is missing from aligned prices: {exc}.") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("Pair prices must be numeric.") from exc
    values = pd.concat([long_price, short_price], axis=1).to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Pair prices must be finite, positive, and nonmissing.")
    result = pd.DataFrame(index=prices.index)
    result[f"price:{long_ticker}"] = long_price
    result[f"price:{short_ticker}"] = short_price
    result["spread"] = long_price - short_price
    result["ratio"] = long_price / short_price
    result[f"return:{long_ticker}"] = long_price.pct_change(fill_method=None)
    result[f"return:{short_ticker}"] = short_price.pct_change(fill_method=None)
    result["rolling_correlation"] = (
        result[f"return:{long_ticker}"]
        .rolling(max(2, int(rolling_window)), min_periods=2)
        .corr(result[f"return:{short_ticker}"])
    )
    result[f"normalized:{long_ticker}"] = (
        initial_index * long_price / long_price.iloc[0]
    )
    result[f"normalized:{short_ticker}"] = (
        initial_index * short_price / short_price.iloc[0]
    )
    return result


def safe_returns(values: pd.Series) -> pd.Series:
    """Percentage changes only while the prior value is strictly positive."""
    values = values.astype(float)
    prior = values.shift(1)
    result = values / prior - 1.0
    result[(prior <= 0) | ~np.isfinite(result)] = np.nan
    return result


def performance_metrics(
    index_values: pd.Series,
    returns: pd.Series | None = None,
    risk_free_rate: float = 0.0,
    initial_value: float | None = None,
) -> dict[str, Any]:
    """Calculate standard historical performance statistics."""
    values = index_values.dropna().astype(float)
    if values.empty:
        return {}
    daily = (
        (safe_returns(values) if returns is None else returns)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    start_date, end_date = values.index[0], values.index[-1]
    initial = float(values.iloc[0]) if initial_value is None else float(initial_value)
    final = float(values.iloc[-1])
    total_return = final / initial - 1.0 if initial > 0 else np.nan
    calendar_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
    years = calendar_days / 365.25
    annualized_return = np.nan
    if years >= 30 / 365.25 and initial > 0 and final > 0:
        annualized_return = (final / initial) ** (1 / years) - 1
    annualized_volatility = (
        float(daily.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(daily) > 1 else np.nan
    )
    running_peak = values.cummax()
    if initial_value is not None:
        running_peak = running_peak.clip(lower=initial)
    drawdown = values / running_peak - 1.0
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS) - 1.0
    sharpe = np.nan
    if len(daily) > 1 and daily.std(ddof=1) > 0:
        sharpe = float(
            (daily.mean() - daily_rf) / daily.std(ddof=1) * math.sqrt(TRADING_DAYS)
        )
    return {
        "start_date": pd.Timestamp(start_date).date().isoformat(),
        "end_date": pd.Timestamp(end_date).date().isoformat(),
        "observations": len(values),
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": annualized_volatility,
        "maximum_drawdown": float(drawdown.min()),
        "best_daily_return": float(daily.max()) if not daily.empty else np.nan,
        "worst_daily_return": float(daily.min()) if not daily.empty else np.nan,
        "sharpe_ratio": sharpe,
        "risk_free_rate": float(risk_free_rate),
        "final_value": final,
    }


def price_statistics(price: pd.Series) -> dict[str, float]:
    returns = price.pct_change(fill_method=None).dropna()
    return {
        "Latest price": float(price.iloc[-1]),
        "Minimum price": float(price.min()),
        "Maximum price": float(price.max()),
        "Mean daily return": float(returns.mean()) if len(returns) else np.nan,
        "Daily volatility": float(returns.std(ddof=1)) if len(returns) > 1 else np.nan,
        "Annualized volatility": float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
        if len(returns) > 1
        else np.nan,
    }
