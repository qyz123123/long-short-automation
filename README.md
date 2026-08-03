# Long–Short Portfolio Lab

An interactive Python/Streamlit application that replaces the manual spreadsheet workflow in *Foundations of Long Short Portfolio*. It downloads and validates historical prices from Yahoo Finance, explores individual securities, compares pairs, and runs both target-weight and non-rebalanced long–short simulations.

This is a historical research and teaching tool. It does not forecast prices, generate trade signals, give investment advice, connect to brokers, or execute orders.

## Quick start

Python 3.11 or newer is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`. Open **Yahoo Data Manager**, enter comma-separated symbols and a date range, and click **Download prices**. The bundled four-security synthetic dataset loads initially so the application also works without a network connection.

To run the checks:

```bash
source .venv/bin/activate
pytest -q
```

To regenerate the deterministic demonstration CSV:

```bash
python sample_data/generate_sample_data.py
```

## Interface

- **Data** downloads as many as 50 Yahoo symbols over an inclusive date range, then validates and previews them. CSV remains a fallback.
- **Security** provides price/date selection, moving averages, levels, drawing tools, statistics, and export.
- **Pair** displays prices, spread, ratio, correlation, both portfolio methods, and exposure drift.
- **Portfolio** builds as many as 20 long/short positions and runs both methods.
- **Comparison** places the latest method paths and metrics side by side.
- **Help** contains formulas, cost treatment, and limitations.

The interface uses a borderless monochrome theme: white backgrounds, black text and chart lines, and typography/underlining for hierarchy.
The sidebar language selector switches the complete interface between Simplified Chinese and English; Simplified Chinese is the default.

Every Plotly chart has a mode-bar camera button for image export. Calculation, aligned-price, metric, and configuration downloads are available as CSV or JSON.

## Input format

No manual input file is required for the normal workflow. Yahoo Finance supplies each security's OHLC, Adjusted Close, and Volume fields. If the CSV fallback is needed, each security should ideally provide:

```text
Ticker, Date, Open, High, Low, Close, Adjusted Close, Volume
```

Only `Date` and at least one recognized price column are required. Common variants such as `symbol`, `trading_date`, `adj_close`, and `close_price` are recognized. A filename becomes the ticker when a Ticker/Symbol column is absent.

Cleaning rules are deliberately auditable:

1. Dates are parsed, normalized, and sorted ascending.
2. Invalid dates are removed.
3. Duplicate ticker/date rows retain the last occurrence and are reported.
4. Price columns are coerced to numeric; zero and negative prices become missing and are reported.
5. Portfolio comparisons use only positive, nonmissing values on the intersection of all selected trading dates. Per-security removal counts are shown.

Adjusted Close is the default when all selected securities have it; Close remains selectable.

## Formulas

For long price \(P_{L,t}\) and short price \(P_{S,t}\):

```text
spread_t = P_L,t - P_S,t
ratio_t  = P_L,t / P_S,t
return_i,t = P_i,t / P_i,t-1 - 1
```

Spread is a dollar-per-share comparison and assumes equal share counts. Ratio indicates relative price strength, but the percentage change of a ratio is not exact portfolio return. A rising ratio generally means the selected long outperformed the selected short over that interval.

### Target-weight/rebalanced method

```text
portfolio_return_t = Σ(direction_i × gross_weight_i × asset_return_i,t)
index_t = index_t-1 × (1 + portfolio_return_t)
```

Directions are `+1` for long and `-1` for short. Gross weights must be nonnegative and sum to 100% within `1e-6`. Gross exposure is the sum of absolute weights; net exposure is the signed sum. Daily is the default. Monthly and quarterly modes allow weights to drift and reset them after the last common trading-date close of each period, so targets govern the next observation.

### Non-rebalanced method

```text
shares_i = initial_allocation_i / initial_price_i
pnl_i,t = direction_i × shares_i × (price_i,t - initial_price_i)
equity_t = initial_capital + Σ pnl_i,t
index_t = 100 × equity_t / initial_capital
exposure_weight_i,t = abs(shares_i × price_i,t) / Σ abs(shares_j × price_j,t)
```

Fractional shares are optional. Whole-share mode rounds to the nearest share. Exposure weights use absolute current position values and therefore drift. If after-cost equity becomes nonpositive, the application displays a prominent warning and suppresses unsafe later percentage returns.

## Costs and metrics

Inputs default to zero:

- Opening transaction cost is `actual gross opening exposure × bps / 10,000`.
- Rebalance transaction cost is `traded absolute turnover × bps / 10,000` at the rebalance close; no unused rebalance is charged on the final observation.
- Short borrow accrues for each observed holding interval at `annual rate / 252` on start-of-interval short exposure or market value.
- Before-cost and after-cost indices are retained together in the audit table.
- Reported cost drag is the difference between before- and after-cost total return; the constant-weight audit also retains the unlinked sum of daily cost rates.

Metrics include dates, observations, total and annualized return, 252-day annualized volatility, maximum drawdown, best/worst daily return, gross/net exposure, final value/index, long/short contribution, full-period pair correlation, and Sharpe ratio. Constant-weight contributions are geometrically linked across dates so the long, short, and cost contributions reconcile exactly to the applicable compounded total return. Annualized return requires at least 30 calendar days. Sharpe is shown only with its visible, editable annual risk-free-rate assumption (zero by default).

## Relationship to the PDF

The implementation preserves the PDF's core workflow and distinctions:

- common-date alignment replaces spreadsheet lookups;
- spread remains an equal-share dollar measure;
- ratio remains a quick relative-strength view rather than a return calculation;
- constant gross weights use signed weighted returns and compounded indices;
- non-rebalanced positions use initial shares, dollar P&L, and naturally drifting weights;
- multi-security returns aggregate direction × weight × return.

Differences and extensions:

- Data validation, alignment diagnostics, metrics, costs, exports, and tests are automated.
- The PDF's primarily daily constant-weight example is extended with month-end and quarter-end rebalancing.
- Transaction and borrow cost assumptions are optional and explicit; the PDF's worked examples generally omit them.
- Exact spreadsheet formatting, screenshots, company selections, and vendor-dependent historical examples are not reproduced. The offline sample is synthetic and deterministic.

## Project layout

```text
app.py                         Streamlit pages and exports
src/data_loader.py             CSV/provider loading and date alignment
src/validation.py              column recognition and quality checks
src/analytics.py               pair calculations and metrics
src/portfolio.py               both simulation engines
src/charts.py                  shared Plotly chart factory
sample_data/synthetic_prices.csv
sample_data/generate_sample_data.py
tests/                         deterministic unit and page-smoke tests
requirements.txt
```

## Limitations

Historical results depend on the selected source and price field and do not predict future outcomes. Taxes, liquidity, bid/ask spreads, market impact, dividends not embedded in the chosen field, borrow availability, corporate actions, currencies, margin, collateral interest, and financing can be incomplete or absent. Short losses can be very large. Review the in-app assumptions page before interpreting results.
