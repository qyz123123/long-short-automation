import sys
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analytics import pair_calculations
from src.data_loader import align_price_series, download_from_yfinance, load_csv_sources
from src.validation import DataValidationError, clean_price_data


def test_date_alignment_keeps_only_common_dates():
    first = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "Adjusted Close": [10, 11, 12],
        }
    )
    second = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "Adjusted Close": [20, 19, 18],
        }
    )
    aligned, report = align_price_series({"A": first, "B": second}, ["A", "B"])
    assert list(aligned.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert aligned.shape == (2, 2)
    assert report.removed_observations == {"A": 1, "B": 1}


def test_spread_ratio_returns_and_normalization_are_correct():
    dates = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame(
        {"LONG": [10.0, 12.0, 15.0], "SHORT": [5.0, 8.0, 10.0]}, index=dates
    )
    result = pair_calculations(
        prices, "LONG", "SHORT", initial_index=100, rolling_window=2
    )
    np.testing.assert_allclose(result["spread"], [5, 4, 5])
    np.testing.assert_allclose(result["ratio"], [2, 1.5, 1.5])
    np.testing.assert_allclose(result["normalized:LONG"], [100, 120, 150])
    assert result["return:LONG"].iloc[1] == pytest.approx(0.2)


def test_validation_reports_and_safely_cleans_bad_rows():
    raw = pd.DataFrame(
        {
            "symbol": ["ABC"] * 6,
            "trading_date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "bad",
                "2024-01-03",
                "2024-01-04",
            ],
            "adj_close": [10, 11, 12, 13, 0, None],
            "close_price": [10, 11, 12, 13, -2, 14],
        }
    )
    cleaned, reports = clean_price_data(raw, source="test.csv")
    frame, report = cleaned["ABC"], reports[0]
    assert report.invalid_dates == 1
    assert report.duplicate_dates == 1
    assert report.nonpositive_prices["Adjusted Close"] == 1
    assert report.nonpositive_prices["Close"] == 1
    assert len(frame) == 4
    assert frame["Date"].is_monotonic_increasing
    assert np.isnan(
        frame.loc[frame["Date"].eq(pd.Timestamp("2024-01-03")), "Adjusted Close"].iloc[
            0
        ]
    )


def test_validation_removes_infinite_prices_and_rejects_an_all_infinite_series():
    mixed = pd.DataFrame(
        {"Date": ["2024-01-01", "2024-01-02"], "Close": [10.0, np.inf]}
    )
    cleaned, reports = clean_price_data(mixed, ticker_hint="MIXED")
    assert reports[0].nonfinite_prices["Close"] == 1
    assert np.isnan(cleaned["MIXED"]["Close"].iloc[-1])

    source = StringIO("Date,Close\n2024-01-01,inf\n")
    source.name = "infinite.csv"
    with pytest.raises(DataValidationError, match="not usable"):
        load_csv_sources([source])


def test_validation_parses_common_mixed_date_formats_without_dropping_rows():
    raw = pd.DataFrame(
        {
            "Date": ["2024-01-02", "01/03/2024", "2024-01-04T16:00:00-05:00"],
            "Close": [10.0, 11.0, 12.0],
        }
    )
    cleaned, reports = clean_price_data(raw, ticker_hint="MIXED")
    assert reports[0].invalid_dates == 0
    assert cleaned["MIXED"]["Date"].tolist() == list(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    )


def test_yahoo_download_normalizes_symbols_and_uses_inclusive_end(monkeypatch):
    calls = []

    def fake_download(ticker, **kwargs):
        calls.append((ticker, kwargs))
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        return pd.DataFrame(
            {
                "Open": [10.0, 11.0],
                "High": [11.0, 12.0],
                "Low": [9.0, 10.0],
                "Close": [10.5, 11.5],
                "Adj Close": [10.4, 11.4],
                "Volume": [1000, 1200],
            },
            index=pd.Index(dates, name="Date"),
        )

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=fake_download)
    )
    downloaded, reports, errors = download_from_yfinance(
        [" aapl ", "AAPL", "msft"], "2024-01-01", "2024-01-03"
    )
    assert errors == []
    assert sorted(downloaded) == ["AAPL", "MSFT"]
    assert len(reports) == 2
    assert [call[0] for call in calls] == ["AAPL", "MSFT"]
    assert calls[0][1]["end"] == "2024-01-04"


def test_generic_price_alias_is_accepted_as_close():
    raw = pd.DataFrame(
        {"timestamp": ["2024-01-02", "2024-01-03"], "price": [20.0, 21.0]}
    )
    cleaned, reports = clean_price_data(raw, ticker_hint="GENERIC")
    assert reports[0].is_valid
    assert cleaned["GENERIC"]["Close"].tolist() == [20.0, 21.0]


def test_provider_invalid_range_returns_error_without_calling_provider(monkeypatch):
    def should_not_run(*args, **kwargs):
        raise AssertionError("provider should not be called")

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=should_not_run)
    )
    frames, reports, errors = download_from_yfinance(
        ["AAPL"], "2024-02-01", "2024-01-01"
    )
    assert frames == {}
    assert reports == []
    assert "start date" in errors[0]


def test_csv_loader_does_not_load_security_with_no_usable_prices():
    source = StringIO("Date,Price\n2024-01-01,0\n2024-01-02,-1\n")
    source.name = "invalid.csv"
    with pytest.raises(DataValidationError, match="not usable"):
        load_csv_sources([source])


def test_yahoo_download_excludes_security_with_no_usable_prices(monkeypatch):
    def fake_download(*args, **kwargs):
        return pd.DataFrame(
            {"Close": [0.0, -1.0]},
            index=pd.Index(pd.bdate_range("2024-01-01", periods=2), name="Date"),
        )

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=fake_download)
    )
    frames, reports, errors = download_from_yfinance(
        ["BAD"], "2024-01-01", "2024-01-02"
    )
    assert frames == {}
    assert len(reports) == 1 and not reports[0].is_valid
    assert "no usable positive prices" in errors[0]


def test_pair_calculation_rejects_infinite_input():
    prices = pd.DataFrame(
        {"A": [10.0, np.inf], "B": [20.0, 21.0]},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    with pytest.raises(ValueError, match="finite"):
        pair_calculations(prices, "A", "B")
