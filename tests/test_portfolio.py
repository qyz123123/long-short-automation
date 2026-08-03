import numpy as np
import pandas as pd
import pytest

from src.portfolio import constant_weight_backtest, non_rebalanced_backtest

DATES = pd.bdate_range("2024-01-01", periods=3)


def test_identical_pair_is_flat_at_fifty_fifty():
    prices = pd.DataFrame({"L": [100, 110, 99], "S": [100, 110, 99]}, index=DATES)
    result = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    np.testing.assert_allclose(
        result.calculations["index_before_costs"], [100, 100, 100]
    )


def test_long_up_ten_percent_adds_five_percent():
    prices = pd.DataFrame({"L": [100, 110], "S": [100, 100]}, index=DATES[:2])
    result = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    assert result.calculations["portfolio_return_before_costs"].iloc[
        -1
    ] == pytest.approx(0.05)
    assert result.calculations["index_before_costs"].iloc[-1] == pytest.approx(105.0)


def test_short_down_ten_percent_adds_five_percent():
    prices = pd.DataFrame({"L": [100, 100], "S": [100, 90]}, index=DATES[:2])
    result = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    assert result.calculations["portfolio_return_before_costs"].iloc[
        -1
    ] == pytest.approx(0.05)


def test_index_compounds_period_returns():
    prices = pd.DataFrame({"L": [100, 110, 99]}, index=DATES)
    result = constant_weight_backtest(prices, {"L": 1}, {"L": 1.0})
    np.testing.assert_allclose(
        result.calculations["index_before_costs"], [100, 110, 99]
    )


def test_non_rebalanced_matches_hand_calculation():
    prices = pd.DataFrame({"L": [100, 110], "S": [50, 45]}, index=DATES[:2])
    result = non_rebalanced_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 500, "S": 500},
        initial_capital=1000,
    )
    final = result.calculations.iloc[-1]
    assert final["pnl:L"] == pytest.approx(50)
    assert final["pnl:S"] == pytest.approx(50)
    assert final["equity_before_costs"] == pytest.approx(1100)
    assert final["index_before_costs"] == pytest.approx(110)


def test_non_rebalanced_weight_drift_uses_absolute_exposures():
    prices = pd.DataFrame({"L": [100, 110], "S": [50, 45]}, index=DATES[:2])
    result = non_rebalanced_backtest(
        prices, {"L": 1, "S": -1}, {"L": 500, "S": 500}, 1000
    )
    final = result.calculations.iloc[-1]
    assert final["exposure_weight:L"] == pytest.approx(0.55)
    assert final["exposure_weight:S"] == pytest.approx(0.45)
    assert final["exposure_weight:L"] + final["exposure_weight:S"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "weights,message",
    [({"L": 0.4, "S": 0.5}, "sum to 100%"), ({"L": -0.5, "S": 1.5}, "nonnegative")],
)
def test_invalid_weights_produce_clear_errors(weights, message):
    prices = pd.DataFrame({"L": [100, 101], "S": [50, 49]}, index=DATES[:2])
    with pytest.raises(ValueError, match=message):
        constant_weight_backtest(prices, {"L": 1, "S": -1}, weights)


def test_costs_reduce_performance_as_expected():
    prices = pd.DataFrame({"L": [100, 110], "S": [100, 100]}, index=DATES[:2])
    no_cost = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    with_cost = constant_weight_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 0.5, "S": 0.5},
        transaction_cost_bps=10,
        annual_borrow_rate=0.252,
    )
    assert (
        with_cost.calculations["index_after_costs"].iloc[-1]
        < no_cost.calculations["index_after_costs"].iloc[-1]
    )
    assert (
        with_cost.metrics_after_costs["total_return"]
        < with_cost.metrics_before_costs["total_return"]
    )


def test_nonpositive_or_missing_prices_are_rejected_at_engine_boundary():
    zero = pd.DataFrame({"L": [100, 0]}, index=DATES[:2])
    with pytest.raises(ValueError, match="positive"):
        constant_weight_backtest(zero, {"L": 1}, {"L": 1})
    missing = pd.DataFrame({"L": [100, np.nan]}, index=DATES[:2])
    with pytest.raises(ValueError, match="nonmissing"):
        non_rebalanced_backtest(missing, {"L": 1}, {"L": 100}, 100)


@pytest.mark.parametrize(
    ("prices", "message"),
    [
        (
            pd.DataFrame({"L": [100, 101]}, index=DATES[:2][::-1]),
            "ascending",
        ),
        (
            pd.DataFrame({"L": [100, 101]}, index=[DATES[0], DATES[0]]),
            "unique",
        ),
        (
            pd.DataFrame({"L": [100, np.inf]}, index=DATES[:2]),
            "finite",
        ),
        (
            pd.DataFrame({"L": ["100", "not-a-price"]}, index=DATES[:2]),
            "numeric",
        ),
    ],
)
def test_engine_rejects_ambiguous_or_invalid_price_boundaries(prices, message):
    with pytest.raises(ValueError, match=message):
        constant_weight_backtest(prices, {"L": 1}, {"L": 1})


def test_engine_rejects_duplicate_ticker_columns():
    prices = pd.DataFrame([[100, 100], [101, 99]], index=DATES[:2], columns=["A", "A"])
    with pytest.raises(ValueError, match="unique ticker"):
        non_rebalanced_backtest(prices, {"A": 1}, {"A": 100})


def test_final_observation_is_not_charged_for_an_unused_rebalance():
    prices = pd.DataFrame({"L": [100, 110, 121], "S": [100, 100, 100]}, index=DATES)
    result = constant_weight_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 0.5, "S": 0.5},
        transaction_cost_bps=10,
    )
    assert result.calculations["rebalanced"].tolist() == [True, True, False]
    assert result.calculations["transaction_turnover"].iloc[1] > 0
    assert result.calculations["transaction_turnover"].iloc[-1] == 0


def test_monthly_rebalance_occurs_only_at_completed_period_boundary():
    dates = pd.to_datetime(["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-01"])
    prices = pd.DataFrame(
        {"L": [100, 102, 104, 106], "S": [100, 100, 100, 100]}, index=dates
    )
    result = constant_weight_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 0.5, "S": 0.5},
        rebalance_frequency="Monthly",
    )
    assert result.calculations["rebalanced"].tolist() == [True, False, True, False]


def test_latest_exposure_and_metrics_include_the_final_price_move():
    prices = pd.DataFrame({"L": [100, 110], "S": [100, 100]}, index=DATES[:2])
    result = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    latest = result.holdings.set_index("Ticker")["Latest exposure"]
    assert latest["L"] == pytest.approx(0.5 * 1.1 / 1.05)
    assert latest["S"] == pytest.approx(0.5 / 1.05)
    assert result.metrics_before_costs["gross_exposure"] == pytest.approx(latest.sum())
    assert result.metrics_before_costs["net_exposure"] == pytest.approx(
        latest["L"] - latest["S"]
    )


def test_random_daily_constant_weight_matches_independent_vectorized_oracle():
    rng = np.random.default_rng(8192)
    dates = pd.bdate_range("2022-01-03", periods=300)
    returns = pd.DataFrame(
        rng.normal(0.0002, 0.012, size=(len(dates), 5)),
        index=dates,
        columns=list("ABCDE"),
    )
    prices = 100 * (1 + returns).cumprod()
    directions = pd.Series({"A": 1, "B": 1, "C": -1, "D": -1, "E": 1})
    weights = pd.Series({"A": 0.10, "B": 0.20, "C": 0.25, "D": 0.15, "E": 0.30})

    result = constant_weight_backtest(prices, directions, weights)
    expected_returns = prices.pct_change().mul(directions * weights).sum(axis=1)
    expected_returns.iloc[0] = 0.0
    expected_index = 100 * (1 + expected_returns).cumprod()

    np.testing.assert_allclose(
        result.calculations["portfolio_return_before_costs"],
        expected_returns,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.calculations["index_before_costs"],
        expected_index,
        rtol=1e-12,
        atol=1e-12,
    )


def test_random_non_rebalanced_path_matches_share_pnl_oracle():
    rng = np.random.default_rng(1205)
    dates = pd.bdate_range("2023-01-02", periods=120)
    changes = pd.DataFrame(
        rng.normal(0.0001, 0.01, size=(len(dates), 4)),
        index=dates,
        columns=list("WXYZ"),
    )
    prices = pd.Series({"W": 40, "X": 80, "Y": 120, "Z": 160}) * (1 + changes).cumprod()
    directions = pd.Series({"W": 1, "X": -1, "Y": 1, "Z": -1})
    allocations = pd.Series({"W": 20_000, "X": 25_000, "Y": 15_000, "Z": 10_000})
    capital = 100_000

    result = non_rebalanced_backtest(prices, directions, allocations, capital)
    shares = allocations / prices.iloc[0]
    expected_pnl = (prices - prices.iloc[0]).mul(shares * directions).sum(axis=1)
    expected_equity = capital + expected_pnl

    np.testing.assert_allclose(
        result.calculations["equity_before_costs"], expected_equity
    )
    np.testing.assert_allclose(
        result.calculations["index_before_costs"], 100 * expected_equity / capital
    )


@pytest.mark.parametrize(
    ("frequency", "period"), [("Monthly", "M"), ("Quarterly", "Q")]
)
def test_random_periodic_rebalancing_matches_independent_dollar_oracle(
    frequency, period
):
    rng = np.random.default_rng(7719)
    dates = pd.bdate_range("2022-01-03", periods=280)
    changes = pd.DataFrame(
        rng.normal(0.0002, 0.013, size=(len(dates), 4)),
        index=dates,
        columns=list("ABCD"),
    )
    prices = pd.Series({"A": 40, "B": 75, "C": 110, "D": 150}) * (1 + changes).cumprod()
    directions = pd.Series({"A": 1, "B": -1, "C": 1, "D": -1})
    targets = pd.Series({"A": 0.15, "B": 0.20, "C": 0.25, "D": 0.40})

    result = constant_weight_backtest(
        prices, directions, targets, rebalance_frequency=frequency
    )

    nav = 1.0
    absolute_positions = targets.copy()
    expected_index = [100.0]
    periods = dates.to_period(period)
    realized_returns = prices.pct_change(fill_method=None)
    for position in range(1, len(dates)):
        asset_returns = realized_returns.iloc[position]
        pnl = float((directions * absolute_positions * asset_returns).sum())
        nav += pnl
        expected_index.append(100.0 * nav)
        absolute_positions = absolute_positions * (1.0 + asset_returns)
        if position < len(dates) - 1 and periods[position] != periods[position + 1]:
            absolute_positions = targets * nav

    np.testing.assert_allclose(
        result.calculations["index_before_costs"],
        expected_index,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.holdings.set_index("Ticker")["Latest exposure"],
        absolute_positions / nav,
        rtol=1e-12,
        atol=1e-12,
    )


def test_returns_remain_safely_blank_after_equity_breach_even_if_equity_recovers():
    dates = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"L": [100.0, 40.0, 60.0, 80.0]}, index=dates)
    result = non_rebalanced_backtest(prices, {"L": 1}, {"L": 200}, initial_capital=100)

    assert result.calculations["equity_after_costs"].tolist() == pytest.approx(
        [100, -20, 20, 60]
    )
    assert result.calculations["portfolio_return_after_costs"].iloc[1] == pytest.approx(
        -1.2
    )
    assert result.calculations["portfolio_return_after_costs"].iloc[2:].isna().all()
    assert result.warnings


def test_opening_transaction_and_borrow_costs_are_applied_exactly():
    prices = pd.DataFrame({"L": [100, 100], "S": [100, 100]}, index=DATES[:2])
    constant = constant_weight_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 0.5, "S": 0.5},
        transaction_cost_bps=100,
        annual_borrow_rate=0.252,
    )
    assert constant.calculations["index_after_costs"].iloc[0] == pytest.approx(99.0)
    assert constant.calculations["borrow_cost_return"].iloc[1] == pytest.approx(0.0005)

    held = non_rebalanced_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 500, "S": 500},
        initial_capital=1000,
        transaction_cost_bps=100,
        annual_borrow_rate=0.252,
    )
    assert held.calculations["equity_after_costs"].iloc[0] == pytest.approx(990.0)
    assert held.calculations["borrow_cost"].iloc[1] == pytest.approx(0.5)


def test_whole_share_transaction_cost_uses_actual_traded_exposure():
    prices = pd.DataFrame({"L": [60.0, 60.0]}, index=DATES[:2])
    result = non_rebalanced_backtest(
        prices,
        {"L": 1},
        {"L": 100},
        initial_capital=100,
        fractional_shares=False,
        transaction_cost_bps=100,
    )
    assert result.holdings.loc[0, "Shares"] == 2
    assert result.calculations["transaction_cost"].iloc[0] == pytest.approx(1.2)
    assert result.calculations["equity_after_costs"].iloc[0] == pytest.approx(98.8)


def test_constant_weight_stops_reporting_performance_after_bankruptcy():
    dates = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"S": [100.0, 220.0, 180.0]}, index=dates)
    result = constant_weight_backtest(prices, {"S": -1}, {"S": 1.0})
    assert result.calculations["index_before_costs"].iloc[1] == pytest.approx(-20.0)
    assert np.isnan(result.calculations["index_before_costs"].iloc[2])
    assert np.isnan(result.calculations["portfolio_return_before_costs"].iloc[2])
    assert result.warnings


def test_linked_constant_weight_contributions_reconcile_to_compounded_return():
    prices = pd.DataFrame({"L": [100.0, 110.0, 99.0]}, index=DATES)
    result = constant_weight_backtest(prices, {"L": 1}, {"L": 1.0})
    contribution = result.holdings.loc[0, "Linked return contribution (before costs)"]
    assert contribution == pytest.approx(-0.01)
    assert result.holdings[
        "Linked return contribution (before costs)"
    ].sum() == pytest.approx(result.metrics_before_costs["total_return"])


def test_audit_tables_include_reproducibility_inputs_for_each_position():
    prices = pd.DataFrame({"L": [100, 110], "S": [50, 45]}, index=DATES[:2])
    constant = constant_weight_backtest(prices, {"L": 1, "S": -1}, {"L": 0.5, "S": 0.5})
    held = non_rebalanced_backtest(
        prices, {"L": 1, "S": -1}, {"L": 600, "S": 400}, 1000
    )
    assert {
        "direction:L",
        "direction:S",
        "target_weight:L",
        "target_weight:S",
    }.issubset(constant.calculations)
    assert {
        "direction:L",
        "direction:S",
        "initial_allocation:L",
        "initial_allocation:S",
    }.issubset(held.calculations)


def test_cost_drag_metric_reconciles_before_and_after_total_returns():
    prices = pd.DataFrame({"L": [100, 100], "S": [100, 100]}, index=DATES[:2])
    constant = constant_weight_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 0.5, "S": 0.5},
        transaction_cost_bps=100,
        annual_borrow_rate=0.252,
    )
    expected_drag = (
        constant.metrics_before_costs["total_return"]
        - constant.metrics_after_costs["total_return"]
    )
    assert constant.metrics_after_costs["total_cost_return"] == pytest.approx(
        expected_drag
    )
    assert constant.metrics_after_costs["cumulative_cost_return"] == pytest.approx(
        0.0105
    )
    assert (
        constant.metrics_after_costs["long_side_contribution"]
        + constant.metrics_after_costs["short_side_contribution"]
        + constant.metrics_after_costs["cost_contribution"]
    ) == pytest.approx(constant.metrics_after_costs["total_return"])

    held = non_rebalanced_backtest(
        prices,
        {"L": 1, "S": -1},
        {"L": 500, "S": 500},
        initial_capital=1000,
        transaction_cost_bps=100,
        annual_borrow_rate=0.252,
    )
    assert (
        held.metrics_after_costs["long_side_contribution"]
        + held.metrics_after_costs["short_side_contribution"]
        + held.metrics_after_costs["cost_contribution"]
    ) == pytest.approx(held.metrics_after_costs["total_return"])
