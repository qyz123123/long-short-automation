"""Input-column normalization and price-data quality checks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adjusted Close"]
CANONICAL_COLUMNS = ["Ticker", "Date", *PRICE_COLUMNS, "Volume"]

_ALIASES = {
    "ticker": "Ticker",
    "symbol": "Ticker",
    "security": "Ticker",
    "instrument": "Ticker",
    "date": "Date",
    "datetime": "Date",
    "timestamp": "Date",
    "tradingdate": "Date",
    "pricedate": "Date",
    "open": "Open",
    "openprice": "Open",
    "high": "High",
    "highprice": "High",
    "low": "Low",
    "lowprice": "Low",
    "close": "Close",
    "closingprice": "Close",
    "closeprice": "Close",
    "price": "Close",
    "last": "Close",
    "lastprice": "Close",
    "adjclose": "Adjusted Close",
    "adjustedclose": "Adjusted Close",
    "adjustedclosingprice": "Adjusted Close",
    "adjclosingprice": "Adjusted Close",
    "volume": "Volume",
    "vol": "Volume",
    "tradingvolume": "Volume",
}


def _column_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def canonical_column_name(value: Any) -> str | None:
    """Return the canonical name for a common market-data column label."""
    return _ALIASES.get(_column_key(value))


@dataclass
class DataQualityReport:
    ticker: str
    source: str
    original_rows: int
    cleaned_rows: int = 0
    invalid_dates: int = 0
    duplicate_dates: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    nonpositive_prices: dict[str, int] = field(default_factory=dict)
    nonfinite_prices: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors and self.cleaned_rows > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"is_valid": self.is_valid}


class DataValidationError(ValueError):
    """Raised when an uploaded file cannot provide a usable price series."""


def clean_price_data(
    raw: pd.DataFrame,
    ticker_hint: str = "SECURITY",
    source: str = "uploaded CSV",
) -> tuple[dict[str, pd.DataFrame], list[DataQualityReport]]:
    """Normalize, validate, split by ticker, and clean a raw market-data table.

    Invalid dates are removed, duplicate ticker/date rows keep their last value,
    and nonpositive prices are changed to missing values so they cannot enter a
    return calculation silently.
    """
    if raw is None or raw.empty:
        raise DataValidationError(f"{source}: the file contains no rows.")

    rename: dict[Any, str] = {}
    seen: set[str] = set()
    for column in raw.columns:
        canonical = canonical_column_name(column)
        if canonical and canonical not in seen:
            rename[column] = canonical
            seen.add(canonical)
    frame = raw.rename(columns=rename).copy()

    if "Date" not in frame.columns:
        raise DataValidationError(
            f"{source}: no date column was recognized. Use a heading such as Date, "
            "Datetime, Timestamp, or Trading Date."
        )
    usable_price_headings = [
        column for column in PRICE_COLUMNS if column in frame.columns
    ]
    if not usable_price_headings:
        raise DataValidationError(
            f"{source}: no usable price column was recognized. Include Close or Adjusted Close."
        )

    if "Ticker" not in frame.columns:
        frame["Ticker"] = ticker_hint
    frame["Ticker"] = (
        frame["Ticker"].fillna(ticker_hint).astype(str).str.strip().str.upper()
    )
    frame.loc[frame["Ticker"].isin(["", "NAN", "NONE"]), "Ticker"] = ticker_hint.upper()

    parsed_dates = pd.to_datetime(
        frame["Date"], errors="coerce", utc=True, format="mixed"
    )
    frame["Date"] = parsed_dates.dt.tz_convert(None).dt.normalize()
    for column in [*usable_price_headings, "Volume"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    reports: list[DataQualityReport] = []
    cleaned: dict[str, pd.DataFrame] = {}
    for ticker, ticker_frame in frame.groupby("Ticker", sort=True, dropna=False):
        ticker = str(ticker).upper()
        part = ticker_frame.copy()
        report = DataQualityReport(
            ticker=ticker,
            source=source,
            original_rows=len(part),
            invalid_dates=int(part["Date"].isna().sum()),
        )
        part = part.loc[part["Date"].notna()].copy()
        report.duplicate_dates = int(part.duplicated("Date", keep="last").sum())
        part = part.drop_duplicates("Date", keep="last").sort_values("Date")

        for column in usable_price_headings:
            nonfinite = part[column].notna() & ~np.isfinite(part[column])
            report.nonfinite_prices[column] = int(nonfinite.sum())
            if nonfinite.any():
                part.loc[nonfinite, column] = np.nan
            count = int((part[column] <= 0).fillna(False).sum())
            report.nonpositive_prices[column] = count
            if count:
                part.loc[part[column] <= 0, column] = np.nan

        report.missing_values = {
            column: int(part[column].isna().sum())
            for column in [*usable_price_headings, "Volume"]
            if column in part.columns
        }
        if report.invalid_dates:
            report.warnings.append(
                f"Removed {report.invalid_dates} row(s) with invalid dates."
            )
        if report.duplicate_dates:
            report.warnings.append(
                f"Found {report.duplicate_dates} duplicate date row(s); kept the last occurrence."
            )
        total_nonpositive = sum(report.nonpositive_prices.values())
        if total_nonpositive:
            report.warnings.append(
                f"Changed {total_nonpositive} nonpositive price value(s) to missing."
            )
        total_nonfinite = sum(report.nonfinite_prices.values())
        if total_nonfinite:
            report.warnings.append(
                f"Changed {total_nonfinite} infinite price value(s) to missing."
            )

        usable = [c for c in usable_price_headings if part[c].notna().any()]
        if not usable:
            report.errors.append(
                "No positive, numeric price values remain after cleaning."
            )
        report.cleaned_rows = len(part)
        ordered = [c for c in CANONICAL_COLUMNS if c in part.columns]
        extras = [c for c in part.columns if c not in ordered]
        cleaned[ticker] = part[ordered + extras].reset_index(drop=True)
        reports.append(report)

    if not cleaned:
        raise DataValidationError(f"{source}: no securities remain after validation.")
    return cleaned, reports
