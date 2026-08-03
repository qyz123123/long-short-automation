"""Yahoo Finance/CSV ingestion and multi-series date alignment."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
import pandas as pd

from .validation import DataQualityReport, DataValidationError, clean_price_data


@dataclass(frozen=True)
class AlignmentReport:
    common_observations: int
    original_valid_observations: dict[str, int]
    removed_observations: dict[str, int]

    @property
    def total_removed(self) -> int:
        return sum(self.removed_observations.values())


def _ticker_from_name(name: str) -> str:
    stem = Path(name).stem.strip().upper()
    return stem or "SECURITY"


def read_csv_source(
    source: str | Path | BinaryIO | TextIO, name: str | None = None
) -> pd.DataFrame:
    """Read a CSV path or file-like object with friendly parser errors."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        label = name or getattr(source, "name", "CSV file")
        raise DataValidationError(
            f"{label}: could not parse CSV data ({exc})."
        ) from exc


def load_csv_sources(
    sources: Iterable[str | Path | BinaryIO | TextIO],
) -> tuple[dict[str, pd.DataFrame], list[DataQualityReport]]:
    """Load one or more CSVs; later files replace an identically named ticker."""
    securities: dict[str, pd.DataFrame] = {}
    reports: list[DataQualityReport] = []
    for source in sources:
        name = (
            str(source)
            if isinstance(source, (str, Path))
            else getattr(source, "name", "SECURITY.csv")
        )
        raw = read_csv_source(source, name=name)
        frames, source_reports = clean_price_data(
            raw, _ticker_from_name(name), source=name
        )
        valid_tickers = {report.ticker for report in source_reports if report.is_valid}
        securities.update(
            {
                ticker: frame
                for ticker, frame in frames.items()
                if ticker in valid_tickers
            }
        )
        reports.extend(source_reports)
    if not securities:
        details = [error for report in reports for error in report.errors]
        detail = "; ".join(details) or "no valid securities remain"
        raise DataValidationError(f"CSV data is not usable: {detail}.")
    return securities, reports


def download_from_yfinance(
    tickers: list[str], start: str, end: str
) -> tuple[dict[str, pd.DataFrame], list[DataQualityReport], list[str]]:
    """Download an inclusive date range from Yahoo through ``yfinance``.

    Every provider error is returned rather than raised so a failed symbol or a
    temporary Yahoo outage cannot terminate the Streamlit application.
    """
    results: dict[str, pd.DataFrame] = {}
    reports: list[DataQualityReport] = []
    errors: list[str] = []
    normalized_tickers = list(
        dict.fromkeys(ticker.strip().upper() for ticker in tickers if ticker.strip())
    )
    if not normalized_tickers:
        return {}, [], ["Enter at least one Yahoo Finance ticker symbol."]
    try:
        start_date = pd.Timestamp(start).normalize()
        end_date = pd.Timestamp(end).normalize()
    except (TypeError, ValueError) as exc:
        return {}, [], [f"Invalid Yahoo Finance date range ({exc})."]
    if start_date > end_date:
        return {}, [], ["Yahoo Finance start date must be on or before the end date."]
    # yfinance treats `end` as exclusive; add a day to honor the UI's inclusive range.
    provider_end = end_date + pd.Timedelta(days=1)
    try:
        import yfinance as yf
    except ImportError:
        return {}, [], ["yfinance is not installed; use CSV upload instead."]

    for ticker in normalized_tickers:
        try:
            downloaded = yf.download(
                ticker,
                start=start_date.date().isoformat(),
                end=provider_end.date().isoformat(),
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=False,
                timeout=15,
            )
            if downloaded.empty:
                errors.append(f"{ticker}: the provider returned no data.")
                continue
            if isinstance(downloaded.columns, pd.MultiIndex):
                downloaded.columns = downloaded.columns.get_level_values(0)
            downloaded = downloaded.reset_index()
            frames, quality = clean_price_data(
                downloaded, ticker_hint=ticker, source=f"yfinance:{ticker}"
            )
            valid_tickers = {report.ticker for report in quality if report.is_valid}
            results.update(
                {
                    symbol: frame
                    for symbol, frame in frames.items()
                    if symbol in valid_tickers
                }
            )
            reports.extend(quality)
            if ticker not in valid_tickers:
                errors.append(f"{ticker}: no usable positive prices were returned.")
        except Exception as exc:  # noqa: BLE001 - third-party provider failures must be isolated
            errors.append(
                f"{ticker}: provider request failed ({exc}). Try a CSV upload."
            )
    return results, reports, errors


def align_price_series(
    securities: dict[str, pd.DataFrame],
    tickers: list[str],
    price_field: str = "Adjusted Close",
    start: object | None = None,
    end: object | None = None,
) -> tuple[pd.DataFrame, AlignmentReport]:
    """Align positive price observations on the intersection of trading dates."""
    selected: dict[str, pd.Series] = {}
    original: dict[str, int] = {}
    for ticker in tickers:
        if ticker not in securities:
            raise DataValidationError(f"Ticker {ticker!r} is not loaded.")
        frame = securities[ticker]
        if price_field not in frame.columns:
            raise DataValidationError(f"{ticker} has no {price_field} column.")
        subset = frame[["Date", price_field]].copy()
        subset["Date"] = pd.to_datetime(subset["Date"], errors="coerce", format="mixed")
        subset[price_field] = pd.to_numeric(subset[price_field], errors="coerce")
        subset = subset.dropna()
        subset = subset.loc[
            np.isfinite(subset[price_field]) & (subset[price_field] > 0)
        ]
        if start is not None:
            subset = subset.loc[subset["Date"] >= pd.Timestamp(start)]
        if end is not None:
            subset = subset.loc[subset["Date"] <= pd.Timestamp(end)]
        series = subset.drop_duplicates("Date", keep="last").set_index("Date")[
            price_field
        ]
        if series.empty:
            raise DataValidationError(
                f"{ticker} has no valid {price_field} observations in the chosen range."
            )
        selected[ticker] = series.rename(ticker)
        original[ticker] = len(series)

    aligned = pd.concat(selected.values(), axis=1, join="inner").sort_index().dropna()
    if aligned.empty:
        raise DataValidationError(
            "The selected securities have no common valid trading dates."
        )
    removed = {ticker: count - len(aligned) for ticker, count in original.items()}
    report = AlignmentReport(len(aligned), original, removed)
    return aligned, report
