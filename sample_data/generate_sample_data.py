"""Regenerate the deterministic offline demonstration data."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=520)
    rng = np.random.default_rng(20250317)
    specifications = {
        "ALPHA": (80.0, 0.00045, 0.012),
        "BETA": (115.0, 0.00018, 0.010),
        "GAMMA": (55.0, -0.00005, 0.014),
        "DELTA": (145.0, 0.00028, 0.009),
    }
    rows = []
    common_factor = rng.normal(0.0, 0.006, len(dates))
    for index, (ticker, (start, drift, volatility)) in enumerate(
        specifications.items()
    ):
        idiosyncratic = rng.normal(0.0, volatility, len(dates))
        log_returns = drift + 0.45 * common_factor + idiosyncratic
        close = start * np.exp(np.cumsum(log_returns))
        overnight = rng.normal(0.0, 0.0025, len(dates))
        open_price = close * np.exp(overnight)
        intraday = np.abs(rng.normal(0.006, 0.002, len(dates)))
        high = np.maximum(open_price, close) * (1.0 + intraday)
        low = np.minimum(open_price, close) * (1.0 - intraday)
        adjustment = 1.0 + (index + 1) * np.linspace(0.00002, 0.002, len(dates))
        adjusted = close * adjustment
        volume = rng.integers(350_000, 3_500_000, len(dates))
        rows.extend(
            {
                "Ticker": ticker,
                "Date": date.date().isoformat(),
                "Open": round(float(o), 6),
                "High": round(float(h), 6),
                "Low": round(float(l), 6),
                "Close": round(float(c), 6),
                "Adjusted Close": round(float(a), 6),
                "Volume": int(v),
            }
            for date, o, h, l, c, a, v in zip(
                dates, open_price, high, low, close, adjusted, volume
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    destination = Path(__file__).with_name("synthetic_prices.csv")
    generate().to_csv(destination, index=False)
    print(f"Wrote {destination} ({len(generate()):,} rows)")
