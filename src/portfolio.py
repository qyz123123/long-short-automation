"""Rebalanced and non-rebalanced long–short portfolio simulation engines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analytics import performance_metrics, safe_returns

WEIGHT_TOLERANCE = 1e-6


def _validated_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return numeric prices with a unique, ascending DatetimeIndex."""
    if prices.empty or len(prices) < 1 or len(prices.columns) < 1:
        raise ValueError("At least one aligned price observation is required.")
    if prices.columns.has_duplicates:
        raise ValueError("Price columns must contain unique ticker names.")

    try:
        dates = pd.DatetimeIndex(pd.to_datetime(prices.index, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Price dates must be valid datetime values.") from exc
    if dates.isna().any():
        raise ValueError("Price dates must be valid datetime values.")
    if dates.has_duplicates:
        raise ValueError("Price dates must be unique.")
    if not dates.is_monotonic_increasing:
        raise ValueError("Price dates must be sorted in ascending order.")

    try:
        validated = prices.astype(float).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError("Prices must be numeric.") from exc
    values = validated.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("Prices must be aligned, positive, and nonmissing.")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and positive.")
    validated.index = dates
    return validated


def _as_series(
    values: pd.Series | dict[str, float], columns: pd.Index, label: str
) -> pd.Series:
    series = pd.Series(values, dtype=float).reindex(columns)
    if series.isna().any():
        missing = ", ".join(series.index[series.isna()].astype(str))
        raise ValueError(f"Missing {label} for: {missing}.")
    return series


def validate_gross_weights(
    weights: pd.Series | dict[str, float], tolerance: float = WEIGHT_TOLERANCE
) -> None:
    series = pd.Series(weights, dtype=float)
    if series.empty:
        raise ValueError("At least one portfolio weight is required.")
    if (~np.isfinite(series)).any() or (series < 0).any():
        raise ValueError("Gross weights must be finite and nonnegative.")
    total = float(series.sum())
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"Gross weights must sum to 100%; current total is {total:.4%}."
        )


def _rebalance_dates(index: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    normalized = frequency.strip().lower()
    if normalized == "daily":
        return set(index[:-1])
    if normalized not in {"monthly", "quarterly"}:
        raise ValueError("Rebalancing frequency must be Daily, Monthly, or Quarterly.")
    period = "M" if normalized == "monthly" else "Q"
    # Rebalance at period-end close, so target weights govern the next return.
    periods = index.to_period(period)
    return {
        index[position]
        for position in range(len(index) - 1)
        if periods[position] != periods[position + 1]
    }


@dataclass
class BacktestResult:
    calculations: pd.DataFrame
    metrics_before_costs: dict
    metrics_after_costs: dict
    holdings: pd.DataFrame
    warnings: list[str]


def constant_weight_backtest(
    prices: pd.DataFrame,
    directions: pd.Series | dict[str, float],
    gross_weights: pd.Series | dict[str, float],
    initial_index: float = 100.0,
    rebalance_frequency: str = "Daily",
    transaction_cost_bps: float = 0.0,
    annual_borrow_rate: float = 0.0,
    risk_free_rate: float = 0.0,
) -> BacktestResult:
    """Simulate target gross weights with daily, monthly, or quarterly rebalancing.

    Transaction costs apply to opening gross exposure and subsequent traded
    turnover. Borrow cost accrues each trading day on start-of-day short exposure.
    """
    prices = _validated_prices(prices)
    if not np.isfinite(initial_index) or initial_index <= 0:
        raise ValueError("Initial index must be positive.")
    if (
        not np.isfinite(transaction_cost_bps)
        or not np.isfinite(annual_borrow_rate)
        or transaction_cost_bps < 0
        or annual_borrow_rate < 0
    ):
        raise ValueError("Cost assumptions must be finite and nonnegative.")
    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("Risk-free rate must be finite and greater than -100%.")
    columns = prices.columns
    direction = _as_series(directions, columns, "direction")
    if not direction.isin([-1.0, 1.0]).all():
        raise ValueError("Each direction must be +1 (Long) or -1 (Short).")
    targets = _as_series(gross_weights, columns, "gross weight")
    validate_gross_weights(targets)

    returns = prices.pct_change(fill_method=None)
    dates = pd.DatetimeIndex(prices.index)
    scheduled = _rebalance_dates(dates, rebalance_frequency)
    current_weights = targets.copy()
    transaction_rate = transaction_cost_bps / 10_000.0
    borrow_daily = annual_borrow_rate / 252.0
    rows: list[dict[str, float | bool]] = []

    for position, date in enumerate(dates):
        row: dict[str, float | bool] = {}
        for ticker in columns:
            row[f"price:{ticker}"] = float(prices.loc[date, ticker])
            row[f"direction:{ticker}"] = float(direction[ticker])
            row[f"target_weight:{ticker}"] = float(targets[ticker])
            row[f"return:{ticker}"] = (
                np.nan if position == 0 else float(returns.loc[date, ticker])
            )
            row[f"start_weight:{ticker}"] = float(current_weights[ticker])

        if position == 0:
            portfolio_return = 0.0
            for ticker in columns:
                row[f"contribution:{ticker}"] = 0.0
            turnover = float(targets.sum())
            borrow_cost = 0.0
            rebalanced = True
            post_weights = targets.copy()
        else:
            day_returns = returns.loc[date]
            contributions = direction * current_weights * day_returns
            portfolio_return = float(contributions.sum())
            for ticker in columns:
                row[f"contribution:{ticker}"] = float(contributions[ticker])
            denominator = 1.0 + portfolio_return
            if denominator <= 0:
                post_weights = pd.Series(np.nan, index=columns)
            else:
                post_weights = current_weights * (1.0 + day_returns) / denominator
            rebalanced = date in scheduled
            turnover = 0.0
            if rebalanced and post_weights.notna().all():
                turnover = float((targets - post_weights).abs().sum())
                post_weights = targets.copy()
            borrow_cost = float((current_weights[direction < 0].sum()) * borrow_daily)

        transaction_cost = turnover * transaction_rate
        row.update(
            {
                "portfolio_return_before_costs": portfolio_return,
                "transaction_turnover": turnover,
                "transaction_cost_return": transaction_cost,
                "borrow_cost_return": borrow_cost,
                "total_cost_return": transaction_cost + borrow_cost,
                "portfolio_return_after_costs": portfolio_return
                - transaction_cost
                - borrow_cost,
                "gross_exposure": float(current_weights.sum()),
                "net_exposure": float((current_weights * direction).sum()),
                "rebalanced": rebalanced,
            }
        )
        rows.append(row)
        current_weights = post_weights

    calculations = pd.DataFrame(rows, index=dates)
    calculations.index.name = "Date"
    calculations["index_before_costs"] = (
        initial_index * (1.0 + calculations["portfolio_return_before_costs"]).cumprod()
    )
    calculations["index_after_costs"] = (
        initial_index * (1.0 + calculations["portfolio_return_after_costs"]).cumprod()
    )

    warnings: list[str] = []
    for label, index_column, return_column in (
        (
            "Before-cost",
            "index_before_costs",
            "portfolio_return_before_costs",
        ),
        ("After-cost", "index_after_costs", "portfolio_return_after_costs"),
    ):
        breached = np.flatnonzero(calculations[index_column].to_numpy() <= 0)
        if len(breached):
            first_position = int(breached[0])
            first_date = calculations.index[first_position]
            warnings.append(
                f"{label} portfolio value became zero or negative on "
                f"{pd.Timestamp(first_date).date()}; subsequent returns and index "
                "values are intentionally left blank."
            )
            if first_position + 1 < len(calculations):
                calculations.iloc[
                    first_position + 1 :,
                    calculations.columns.get_loc(return_column),
                ] = np.nan
                calculations.iloc[
                    first_position + 1 :,
                    calculations.columns.get_loc(index_column),
                ] = np.nan

    latest_weights = current_weights.copy()
    valid_before_returns = calculations["portfolio_return_before_costs"].dropna()
    future_before_growth = (
        (1.0 + valid_before_returns.iloc[::-1])
        .cumprod()
        .shift(1, fill_value=1.0)
        .iloc[::-1]
    )
    total_contrib = pd.Series(
        {
            ticker: float(
                (
                    calculations.loc[
                        valid_before_returns.index, f"contribution:{ticker}"
                    ]
                    * future_before_growth
                ).sum()
            )
            for ticker in columns
        }
    )
    valid_after_returns = calculations["portfolio_return_after_costs"].dropna()
    future_after_growth = (
        (1.0 + valid_after_returns.iloc[::-1])
        .cumprod()
        .shift(1, fill_value=1.0)
        .iloc[::-1]
    )
    after_total_contrib = pd.Series(
        {
            ticker: float(
                (
                    calculations.loc[
                        valid_after_returns.index, f"contribution:{ticker}"
                    ]
                    * future_after_growth
                ).sum()
            )
            for ticker in columns
        }
    )
    cost_contribution = float(
        (
            -calculations.loc[valid_after_returns.index, "total_cost_return"]
            * future_after_growth
        ).sum()
    )
    holdings = pd.DataFrame(
        {
            "Ticker": columns,
            "Direction": np.where(direction.values > 0, "Long", "Short"),
            "Gross weight": targets.values,
            "Latest exposure": latest_weights.values,
            "Linked return contribution (before costs)": total_contrib.values,
        }
    )
    before = performance_metrics(
        calculations["index_before_costs"],
        calculations["portfolio_return_before_costs"].iloc[1:],
        risk_free_rate,
        initial_index,
    )
    after = performance_metrics(
        calculations["index_after_costs"],
        calculations["portfolio_return_after_costs"].iloc[1:],
        risk_free_rate,
        initial_index,
    )
    before.update(
        gross_exposure=float(latest_weights.sum()),
        net_exposure=float((latest_weights * direction).sum()),
        long_side_contribution=float(total_contrib[direction > 0].sum()),
        short_side_contribution=float(total_contrib[direction < 0].sum()),
    )
    after.update(
        gross_exposure=float(latest_weights.sum()),
        net_exposure=float((latest_weights * direction).sum()),
        long_side_contribution=float(after_total_contrib[direction > 0].sum()),
        short_side_contribution=float(after_total_contrib[direction < 0].sum()),
        cost_contribution=cost_contribution,
        total_cost_return=float(before["total_return"] - after["total_return"]),
        cumulative_cost_return=float(calculations["total_cost_return"].sum()),
    )
    return BacktestResult(calculations, before, after, holdings, warnings)


def non_rebalanced_backtest(
    prices: pd.DataFrame,
    directions: pd.Series | dict[str, float],
    allocations: pd.Series | dict[str, float],
    initial_capital: float = 100_000.0,
    fractional_shares: bool = True,
    transaction_cost_bps: float = 0.0,
    annual_borrow_rate: float = 0.0,
    risk_free_rate: float = 0.0,
) -> BacktestResult:
    """Establish positions on the first date, then hold without rebalancing."""
    prices = _validated_prices(prices)
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")
    if (
        not np.isfinite(transaction_cost_bps)
        or not np.isfinite(annual_borrow_rate)
        or transaction_cost_bps < 0
        or annual_borrow_rate < 0
    ):
        raise ValueError("Cost assumptions must be finite and nonnegative.")
    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("Risk-free rate must be finite and greater than -100%.")
    columns = prices.columns
    direction = _as_series(directions, columns, "direction")
    if not direction.isin([-1.0, 1.0]).all():
        raise ValueError("Each direction must be +1 (Long) or -1 (Short).")
    allocation = _as_series(allocations, columns, "initial allocation")
    if (allocation < 0).any() or not np.isfinite(allocation).all():
        raise ValueError("Initial allocations must be finite and nonnegative.")
    if allocation.sum() <= 0:
        raise ValueError("At least one initial allocation must be positive.")

    initial_prices = prices.iloc[0]
    shares = allocation / initial_prices
    if not fractional_shares:
        shares = shares.round(0)
    absolute_values = prices.mul(shares, axis=1)
    signed_values = absolute_values.mul(direction, axis=1)
    pnl = prices.subtract(initial_prices, axis=1).mul(shares * direction, axis=1)
    daily_pnl = pnl.diff().fillna(0.0)
    equity_before = initial_capital + pnl.sum(axis=1)
    opening_gross_value = float(absolute_values.iloc[0].sum())
    opening_cost = opening_gross_value * transaction_cost_bps / 10_000.0
    daily_borrow = (
        absolute_values.loc[:, direction < 0].sum(axis=1).shift(1, fill_value=0.0)
        * annual_borrow_rate
        / 252.0
    )
    cumulative_cost = opening_cost + daily_borrow.cumsum()
    equity_after = equity_before - cumulative_cost
    gross_value = absolute_values.sum(axis=1)
    exposure_weights = absolute_values.div(gross_value.replace(0, np.nan), axis=0)

    calculation_columns: dict[str, object] = {}
    for ticker in columns:
        calculation_columns[f"price:{ticker}"] = prices[ticker]
        calculation_columns[f"direction:{ticker}"] = float(direction[ticker])
        calculation_columns[f"initial_allocation:{ticker}"] = float(allocation[ticker])
        calculation_columns[f"shares:{ticker}"] = float(shares[ticker])
        calculation_columns[f"position_value:{ticker}"] = signed_values[ticker]
        calculation_columns[f"exposure_weight:{ticker}"] = exposure_weights[ticker]
        calculation_columns[f"pnl:{ticker}"] = pnl[ticker]
        calculation_columns[f"daily_pnl:{ticker}"] = daily_pnl[ticker]
        calculation_columns[f"return_contribution:{ticker}"] = (
            daily_pnl[ticker] / initial_capital
        )
    transaction_cost = pd.Series(0.0, index=prices.index)
    transaction_cost.iloc[0] = opening_cost
    before_returns = safe_returns(equity_before)
    after_returns = safe_returns(equity_after)
    for equity, returns_series in (
        (equity_before, before_returns),
        (equity_after, after_returns),
    ):
        breached = np.flatnonzero(equity.to_numpy() <= 0)
        if len(breached) and breached[0] + 1 < len(returns_series):
            returns_series.iloc[breached[0] + 1 :] = np.nan
    calculation_columns.update(
        {
            "gross_exposure_value": gross_value,
            "net_exposure_value": signed_values.sum(axis=1),
            "borrow_cost": daily_borrow,
            "transaction_cost": transaction_cost,
            "cumulative_cost": cumulative_cost,
            "equity_before_costs": equity_before,
            "equity_after_costs": equity_after,
            "portfolio_return_before_costs": before_returns,
            "portfolio_return_after_costs": after_returns,
            "index_before_costs": 100.0 * equity_before / initial_capital,
            "index_after_costs": 100.0 * equity_after / initial_capital,
        }
    )
    calculations = pd.DataFrame(calculation_columns, index=prices.index)
    calculations.index.name = "Date"

    holdings = pd.DataFrame(
        {
            "Ticker": columns,
            "Direction": np.where(direction.values > 0, "Long", "Short"),
            "Initial price": initial_prices.values,
            "Latest price": prices.iloc[-1].values,
            "Initial allocation": allocation.values,
            "Shares": shares.values,
            "Current exposure": absolute_values.iloc[-1].values,
            "Current exposure weight": exposure_weights.iloc[-1].values,
            "P/L contribution": pnl.iloc[-1].values,
            "Portfolio-return contribution": (pnl.iloc[-1] / initial_capital).values,
        }
    )
    warnings: list[str] = []
    if (equity_after <= 0).any():
        first = equity_after.index[equity_after <= 0][0]
        warnings.append(
            f"Portfolio equity became zero or negative on {pd.Timestamp(first).date()}; "
            "subsequent percentage returns are intentionally left blank."
        )
    before = performance_metrics(
        calculations["index_before_costs"],
        calculations["portfolio_return_before_costs"],
        risk_free_rate,
        100.0,
    )
    after = performance_metrics(
        calculations["index_after_costs"],
        calculations["portfolio_return_after_costs"],
        risk_free_rate,
        100.0,
    )
    long_pnl = float(pnl.iloc[-1][direction > 0].sum())
    short_pnl = float(pnl.iloc[-1][direction < 0].sum())
    before.update(
        gross_exposure=float(gross_value.iloc[-1] / initial_capital),
        net_exposure=float(signed_values.iloc[-1].sum() / initial_capital),
        long_side_contribution=long_pnl / initial_capital,
        short_side_contribution=short_pnl / initial_capital,
        final_portfolio_value=float(equity_before.iloc[-1]),
    )
    after.update(
        gross_exposure=float(gross_value.iloc[-1] / initial_capital),
        net_exposure=float(signed_values.iloc[-1].sum() / initial_capital),
        long_side_contribution=long_pnl / initial_capital,
        short_side_contribution=short_pnl / initial_capital,
        cost_contribution=-float(cumulative_cost.iloc[-1] / initial_capital),
        total_cost=float(cumulative_cost.iloc[-1]),
        total_cost_return=float(before["total_return"] - after["total_return"]),
        final_portfolio_value=float(equity_after.iloc[-1]),
    )
    return BacktestResult(calculations, before, after, holdings, warnings)
