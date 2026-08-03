"""Streamlit interface for the Long–Short Portfolio Lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import pair_calculations, price_statistics
from src.charts import line_chart as chart_factory
from src.data_loader import align_price_series, download_from_yfinance, load_csv_sources
from src.portfolio import constant_weight_backtest, non_rebalanced_backtest
from src.validation import DataValidationError

APP_ROOT = Path(__file__).parent
SAMPLE_FILE = APP_ROOT / "sample_data" / "synthetic_prices.csv"
PAGES = ["data", "security", "pair", "portfolio", "comparison", "help"]

ZH = {
    "Data": "数据",
    "Security": "个股",
    "Pair": "配对",
    "Portfolio": "组合",
    "Comparison": "对比",
    "Help": "帮助",
    "Long–Short": "多空组合",
    "Download historical prices from Yahoo Finance.": "从雅虎财经下载历史价格。",
    "Enter symbols and dates. CSV is available only as a fallback.": "输入股票代码和日期。CSV 仅作为备用。",
    "Yahoo Finance": "雅虎财经",
    "CSV fallback": "CSV 备用",
    "Yahoo ticker symbols": "雅虎股票代码",
    "Comma-separated Yahoo symbols. Examples: AAPL, MSFT, BRK-B, ^GSPC.": "用英文逗号分隔，例如 AAPL、MSFT、BRK-B、^GSPC。",
    "Historical date range": "历史日期范围",
    "Replace currently loaded data": "替换当前数据",
    "Download prices": "下载价格",
    "Choose both a start and end date.": "请选择开始和结束日期。",
    "Download at most 50 tickers in one request.": "每次最多下载 50 个股票代码。",
    "Yahoo Finance did not return any usable series. The existing data was preserved.": "雅虎财经未返回可用数据；现有数据已保留。",
    "Use this only for custom data or when Yahoo is unavailable.": "仅在使用自定义数据或雅虎不可用时使用。",
    "Historical price CSV files": "历史价格 CSV 文件",
    "Use one file per ticker or a combined file with a Ticker/Symbol column.": "每个代码一个文件，或使用包含 Ticker/Symbol 列的合并文件。",
    "Load CSV data": "载入 CSV",
    "Restore bundled sample": "恢复示例数据",
    "Synthetic sample restored.": "示例数据已恢复。",
    "Securities": "证券",
    "Source": "来源",
    "Bundled synthetic sample": "内置模拟数据",
    "No data loaded": "未载入数据",
    "No usable data is loaded.": "尚未载入可用数据。",
    "Preview ticker": "预览代码",
    "Detailed quality report": "详细质量报告",
    "Ticker": "代码",
    "Rows": "行数",
    "Start": "开始",
    "End": "结束",
    "Duplicate dates": "重复日期",
    "Invalid dates": "无效日期",
    "Nonpositive prices": "非正价格",
    "Missing values": "缺失值",
    "Status": "状态",
    "Ready": "可用",
    "Review": "需检查",
    "Date": "日期",
    "Open": "开盘",
    "High": "最高",
    "Low": "最低",
    "Close": "收盘",
    "Adjusted Close": "复权收盘",
    "Volume": "成交量",
    "Price, moving averages, and returns.": "价格、移动平均线与收益。",
    "Load data in Data Manager first.": "请先在“数据”页面载入数据。",
    "Price field": "价格字段",
    "Analysis range": "分析范围",
    "Choose both dates.": "请选择两个日期。",
    "Moving-average periods": "移动平均周期",
    "Comma-separated trading-day windows, such as 20, 60, 200": "用英文逗号分隔交易日周期，例如 20、60、200",
    "Moving-average periods must be positive whole numbers; using 60.": "移动平均周期必须是正整数；已使用 60。",
    "Add support/resistance levels": "添加支撑/阻力线",
    "Support": "支撑",
    "Resistance": "阻力",
    "Enable Plotly line-drawing mode": "启用图表画线",
    "Drawn shapes are visual annotations and are not exported as calculations.": "绘制的线条仅作标注，不会导出为计算数据。",
    "Price": "价格",
    "Latest": "最新",
    "Minimum": "最低",
    "Maximum": "最高",
    "Ann. volatility": "年化波动率",
    "Download explored series": "下载个股数据",
    "Spread, ratio, correlation, and performance.": "价差、比率、相关性与表现。",
    "Load at least two securities in Data Manager.": "请在“数据”页面至少载入两只证券。",
    "Long ticker": "多头代码",
    "Short ticker": "空头代码",
    "The pair has no common usable price field.": "该配对没有共同可用的价格字段。",
    "Common date range": "共同日期范围",
    "Initial index": "初始指数",
    "Long gross weight": "多头总权重",
    "Short gross weight": "空头总权重",
    "Correlation window": "相关性窗口",
    "Costs, rebalancing, and capital": "成本、再平衡与资金",
    "Rebalancing": "再平衡",
    "Daily": "每日",
    "Monthly": "每月",
    "Quarterly": "每季度",
    "Transaction cost (bps)": "交易成本（基点）",
    "Annual short-borrow cost": "年化融券成本",
    "Annual risk-free rate": "年化无风险利率",
    "Risk-free rate": "无风险利率",
    "Non-rebalanced initial capital": "非再平衡初始资金",
    "Spread": "价差",
    "Ratio": "比率",
    "Spread assumes equal shares. Ratio shows relative strength, not portfolio return. Constant weights rebalance; held-position weights drift.": "价差假设股数相等。比率表示相对强弱，并非组合收益。恒定权重会再平衡；持有仓位的权重会漂移。",
    "Normalize pair prices to initial index": "将配对价格标准化至初始指数",
    "Aligned pair prices": "对齐后的配对价格",
    "Indexed value": "指数值",
    "Dollars per share": "每股美元",
    "Price ratio": "价格比率",
    "Correlation": "相关性",
    "Method comparison": "方法对比",
    "Index": "指数",
    "Non-rebalanced gross exposure weights drift": "非再平衡总敞口权重漂移",
    "Share of gross exposure": "总敞口占比",
    "Constant-weight metrics after costs": "成本后恒定权重指标",
    "Total return": "总收益",
    "Ann. return": "年化收益",
    "Max drawdown": "最大回撤",
    "Sharpe": "夏普比率",
    "Auditable calculations and exports": "可审计计算与导出",
    "Aligned prices CSV": "对齐价格 CSV",
    "Calculations CSV": "计算明细 CSV",
    "Metrics JSON": "指标 JSON",
    "Configuration JSON": "配置 JSON",
    "Build and compare long–short methods.": "构建并比较多空方法。",
    "Direction": "方向",
    "Long": "多头",
    "Short": "空头",
    "Gross Weight %": "总权重 %",
    "Initial Allocation $": "初始配置金额",
    "The educational builder supports up to 20 positions. Remove extra rows.": "组合最多支持 20 个仓位；请删除多余行。",
    "Add at least one holding.": "请至少添加一个持仓。",
    "Each ticker may appear only once in a portfolio.": "每个代码在组合中只能出现一次。",
    "Initial capital": "初始资金",
    "Fractional shares": "允许小数股",
    "The holdings have no common usable price field.": "持仓没有共同可用的价格字段。",
    "The selected securities have no overlapping valid history.": "所选证券没有重叠的有效历史区间。",
    "Portfolio date range": "组合日期范围",
    "Fewer than 30 common observations remain; annualized results may be unavailable or unstable.": "共同观测少于 30 个；年化结果可能不可用或不稳定。",
    "Portfolio method comparison — after costs": "组合方法对比——成本后",
    "Index (100 = start)": "指数（起点 = 100）",
    "Constant weight": "恒定权重",
    "Non-rebalanced": "非再平衡",
    "Held-position holdings at latest date": "最新日期的持有仓位",
    "Constant-weight holdings and full audit table": "恒定权重持仓与完整审计表",
    "Rebalanced and held-position results.": "再平衡与持有仓位结果。",
    "Run a pair or portfolio analysis first.": "请先运行配对或组合分析。",
    "One history, different portfolio mechanics": "同一历史，不同组合机制",
    "Method": "方法",
    "Constant weight follows a target allocation. Non-rebalanced holds the initial shares. Neither is a forecast.": "恒定权重遵循目标配置；非再平衡持有初始股数。两者都不是预测。",
    "Formulas and assumptions.": "公式与假设。",
    "Formulas": "公式",
    "Costs": "成本",
    "Limits": "限制",
    "Transaction costs apply to opening and rebalancing turnover. Borrow cost applies daily to short exposure.": "交易成本作用于建仓和再平衡换手；融券成本按日作用于空头敞口。",
    "Education and research only. Not investment advice.": "仅供教育与研究，不构成投资建议。",
    "Historical analysis only.": "仅供历史分析。",
    "Showing the latest {shown} of {total} rows.": "显示最近 {shown} 行，共 {total} 行。",
    "Common trading dates: {count}. Alignment removal — {detail}.": "共同交易日：{count}。对齐剔除：{detail}。",
    "removed": "条已剔除",
    "Downloaded and validated {count} series: {tickers}.": "已下载并验证 {count} 个序列：{tickers}。",
    "Loaded {count} valid security series.": "已载入 {count} 个有效证券序列。",
    "Skipped invalid security {ticker}: {detail}": "已跳过无效证券 {ticker}：{detail}",
    "Download cleaned {ticker}": "下载清洗后的 {ticker}",
    "Current analysis: {name}": "当前分析：{name}",
    "Full-period pair return correlation: {corr}. Sharpe assumes {rate} annual risk-free rate.": "全区间配对收益相关性：{corr}。夏普比率假设年化无风险利率为 {rate}。",
    "Latest price": "最新价格",
    "Minimum price": "最低价格",
    "Maximum price": "最高价格",
    "Annualized volatility": "年化波动率",
    "Mean daily return": "日均收益率",
    "Daily volatility": "日波动率",
    "Series": "序列",
    "Gross weight": "总权重",
    "Latest exposure": "最新敞口",
    "Return contribution": "收益贡献",
    "Linked return contribution (before costs)": "复合链接收益贡献（成本前）",
    "Initial price": "初始价格",
    "Initial allocation": "初始配置",
    "Shares": "股数",
    "Current exposure": "当前敞口",
    "Current exposure weight": "当前敞口权重",
    "P/L contribution": "盈亏贡献",
    "Portfolio-return contribution": "组合收益贡献",
    "start_date": "开始日期",
    "end_date": "结束日期",
    "observations": "观测数",
    "total_return": "总收益",
    "annualized_return": "年化收益",
    "annualized_volatility": "年化波动率",
    "maximum_drawdown": "最大回撤",
    "best_daily_return": "最佳单日收益",
    "worst_daily_return": "最差单日收益",
    "sharpe_ratio": "夏普比率",
    "risk_free_rate": "无风险利率",
    "final_value": "最终数值",
    "final_portfolio_value": "最终组合价值",
    "gross_exposure": "总敞口",
    "net_exposure": "净敞口",
    "long_side_contribution": "多头贡献",
    "short_side_contribution": "空头贡献",
    "cost_contribution": "成本贡献",
    "total_cost": "总成本",
    "total_cost_return": "成本收益影响",
    "cumulative_cost_return": "累计成本率（未复合）",
    "A rising ratio generally means the selected long outperformed the selected short over that interval.": "比率上升通常表示所选多头在该区间跑赢所选空头。",
    "Opening transaction cost uses actual gross opening exposure. Rebalance cost uses traded absolute turnover at the rebalance close. Short-borrow cost accrues for each observed holding interval at the annual rate divided by 252, using start-of-interval short exposure.": "建仓交易成本按实际建仓总敞口计算；再平衡成本按再平衡收盘时的绝对换手计算；融券成本在每个观测持有区间计提，使用区间起始空头敞口乘以年化费率除以 252。",
}

PAGE_LABELS = {
    "data": "Data",
    "security": "Security",
    "pair": "Pair",
    "portfolio": "Portfolio",
    "comparison": "Comparison",
    "help": "Help",
}


def is_chinese() -> bool:
    return st.session_state.get("language", "zh") == "zh"


def tr(text: str) -> str:
    return ZH.get(text, text) if is_chinese() else text


def tr_format(text: str, **values: Any) -> str:
    return tr(text).format(**values)


def line_chart(*args: Any, **kwargs: Any):
    """Build charts with interface-language axis and legend labels."""
    kwargs.setdefault("x_title", tr("Date"))
    kwargs.setdefault("legend_title", tr("Series"))
    return chart_factory(*args, **kwargs)


st.set_page_config(
    page_title="Long–Short Portfolio Lab",
    page_icon="↕",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    [data-testid="stHeader"], [data-testid="stToolbar"] {
        background: #ffffff !important;
        color: #000000 !important;
    }
    * {color: #000000 !important; border-color: transparent !important; box-shadow: none !important;}
    .block-container {max-width: 1180px; padding-top: 2.25rem; padding-bottom: 4rem;}
    [data-testid="stSidebar"] {border: none !important;}
    [data-testid="stSidebarContent"] {padding-top: 2rem;}
    [data-testid="stForm"], [data-testid="stMetric"], [data-testid="stAlert"],
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stMetric"] {padding: 0 !important;}
    [data-testid="stAlert"] {padding: .35rem 0 !important;}
    [data-testid="stAlert"] svg {display: none !important;}
    [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
    [data-baseweb="textarea"], [data-baseweb="popover"], [data-baseweb="menu"],
    [data-baseweb="calendar"], [data-baseweb="datepicker"] {
        background: #ffffff !important;
        border: none !important;
        border-radius: 0 !important;
        box-shadow: inset 0 -1px 0 #000000 !important;
    }
    [data-baseweb="popover"], [data-baseweb="menu"], [data-baseweb="calendar"] {
        box-shadow: none !important;
    }
    [data-baseweb="calendar"] [role="gridcell"]::before,
    [data-baseweb="calendar"] [role="gridcell"]::after {
        background: #ffffff !important;
        border-color: transparent !important;
        box-shadow: none !important;
    }
    [data-baseweb="calendar"] [role="gridcell"][aria-label^="Selected"] {
        background: #ffffff !important;
        color: #000000 !important;
        font-weight: 700 !important;
        text-decoration: underline !important;
        text-underline-offset: .2rem;
    }
    [data-baseweb="calendar"] [role="gridcell"]:hover {
        background: #ffffff !important;
        font-weight: 700 !important;
        text-decoration: underline !important;
    }
    input, textarea {background: #ffffff !important; color: #000000 !important; caret-color: #000000 !important;}
    button, [role="button"] {border: none !important; border-radius: 0 !important; box-shadow: none !important;}
    div.stButton > button, div.stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
        background: transparent !important;
        color: #000000 !important;
        font-weight: 700 !important;
        text-decoration: underline !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {background: transparent !important;}
    [data-baseweb="tab-list"] {gap: 1.5rem; border: none !important;}
    [data-baseweb="tab"] {background: transparent !important; padding-left: 0; padding-right: 0;}
    [data-baseweb="tab"][aria-selected="true"] {font-weight: 700; text-decoration: underline;}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display: none !important;}
    [role="tablist"]::after {display: none !important;}
    hr {display: none !important;}
    a {color: #000000 !important; text-decoration: underline !important;}
    .subtle {color: #000000 !important; font-style: italic; margin-top: -.5rem;}
    .minimal-note {font-style: italic; margin: .25rem 0 1.25rem 0;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {opacity: 1 !important;}
    .plain-table {overflow-x: auto; margin: .25rem 0 1.25rem 0;}
    .plain-table table {width: 100%; border-collapse: collapse; background: #ffffff;}
    .plain-table th, .plain-table td {
        border: none !important;
        background: #ffffff !important;
        color: #000000 !important;
        text-align: left;
        padding: .35rem .75rem .35rem 0;
        white-space: nowrap;
    }
    .plain-table th {font-weight: 700; text-decoration: underline;}
    h1, h2, h3 {letter-spacing: -.025em;}
    </style>
    <style>
    /* Keep Streamlit's canvas/table chrome visually quiet. */
    [data-testid="stDataFrame"] > div, [data-testid="stDataFrameResizable"] {
        border: none !important; border-radius: 0 !important;
    }
    .stDataFrameGlideDataEditor {
        --gdg-bg-header: #ffffff !important;
        --gdg-bg-group-header: #ffffff !important;
        --gdg-border-color: transparent !important;
        --gdg-horizontal-border-color: transparent !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_sample() -> tuple[dict[str, pd.DataFrame], list]:
    return load_csv_sources([SAMPLE_FILE])


if "securities" not in st.session_state:
    try:
        st.session_state.securities, st.session_state.quality_reports = _load_sample()
        st.session_state.data_source_label = "Bundled synthetic sample"
    except (DataValidationError, OSError):
        st.session_state.securities, st.session_state.quality_reports = {}, []
        st.session_state.data_source_label = "No data loaded"


def replace_loaded_data(
    securities: dict[str, pd.DataFrame], reports: list, source_label: str
) -> None:
    """Replace the active universe and clear state tied to the old universe."""
    st.session_state.securities = securities
    st.session_state.quality_reports = reports
    st.session_state.data_source_label = source_label
    st.session_state.pop("last_analysis", None)
    st.session_state.pop("portfolio_editor", None)
    stale_prefixes = (
        "portfolio_table_",
        "explorer_",
        "pair_",
        "builder_",
    )
    for key in list(st.session_state):
        if key.startswith(stale_prefixes):
            del st.session_state[key]


def page_header(kicker: str, title: str, description: str) -> None:
    st.title(tr(title))
    st.markdown(f'<p class="subtle">{tr(description)}</p>', unsafe_allow_html=True)


def available_price_fields(tickers: list[str]) -> list[str]:
    securities = st.session_state.securities
    preferred = ["Adjusted Close", "Close", "Open", "High", "Low"]
    return [
        field
        for field in preferred
        if all(
            field in securities[ticker].columns
            and securities[ticker][field].notna().any()
            for ticker in tickers
        )
    ]


def localized_selectbox(
    container: Any, label: str, options: list[str], key: str
) -> str:
    """Display translated choices while returning the stable English value."""
    displayed = [tr(option) for option in options]
    selected = container.selectbox(
        tr(label), displayed, key=f"{key}_{st.session_state.get('language', 'zh')}"
    )
    return options[displayed.index(selected)]


def format_metric_value(name: str, value: Any) -> str:
    if value is None or (
        isinstance(value, (float, np.floating)) and not np.isfinite(value)
    ):
        return "暂无" if is_chinese() else "N/A"
    if name in {"start_date", "end_date"}:
        return str(value)
    if name in {"observations"}:
        return f"{int(value):,}"
    if name in {"final_value", "final_portfolio_value", "total_cost"}:
        return f"{float(value):,.2f}"
    if (
        "exposure" in name
        or "return" in name
        or "drawdown" in name
        or "volatility" in name
        or "contribution" in name
        or name in {"risk_free_rate", "total_cost_return"}
    ):
        return f"{float(value):.2%}"
    if name == "sharpe_ratio":
        return f"{float(value):.2f}"
    return f"{float(value):,.2f}" if isinstance(value, (float, int)) else str(value)


def metric_strip(metrics: dict[str, Any], items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (key, label) in zip(columns, items):
        column.metric(tr(label), format_metric_value(key, metrics.get(key)))


def to_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=True).encode("utf-8")


def plain_table(
    frame: pd.DataFrame, max_rows: int = 30, include_index: bool = False
) -> None:
    """Render a compact read-only table without grid lines or container chrome."""
    view = frame.tail(max_rows).copy()
    view = view.rename(columns=lambda column: tr(str(column)))
    view = view.replace(
        {
            "Long": tr("Long"),
            "Short": tr("Short"),
            "Ready": tr("Ready"),
            "Review": tr("Review"),
        }
    )
    if view.index.name:
        view.index.name = tr(str(view.index.name))
    st.markdown(
        f'<div class="plain-table">{view.to_html(index=include_index, border=0, escape=True, na_rep="")}</div>',
        unsafe_allow_html=True,
    )
    if len(frame) > max_rows:
        st.caption(
            tr_format(
                "Showing the latest {shown} of {total} rows.",
                shown=max_rows,
                total=f"{len(frame):,}",
            )
        )


def json_bytes(value: Any) -> bytes:
    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): clean(inner) for key, inner in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(inner) for inner in item]
        if isinstance(item, (pd.Timestamp, np.datetime64)):
            return str(item)
        if isinstance(item, (np.integer, np.floating)):
            item = item.item()
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    return json.dumps(clean(value), indent=2, default=str, allow_nan=False).encode(
        "utf-8"
    )


def date_bounds(tickers: list[str], field: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    starts, ends = [], []
    for ticker in tickers:
        valid = st.session_state.securities[ticker].dropna(subset=[field])
        starts.append(valid["Date"].min())
        ends.append(valid["Date"].max())
    return max(starts), min(ends)


def alignment_caption(report) -> None:
    detail = ", ".join(
        f"{ticker}: {removed} {tr('removed')}"
        for ticker, removed in report.removed_observations.items()
    )
    st.caption(
        tr_format(
            "Common trading dates: {count}. Alignment removal — {detail}.",
            count=f"{report.common_observations:,}",
            detail=detail,
        )
    )


def render_downloads(
    prefix: str,
    prices: pd.DataFrame,
    calculations: pd.DataFrame,
    metrics: dict,
    config: dict,
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button(
        tr("Aligned prices CSV"),
        to_csv(prices),
        f"{prefix}_aligned_prices.csv",
        "text/csv",
    )
    c2.download_button(
        tr("Calculations CSV"),
        to_csv(calculations),
        f"{prefix}_calculations.csv",
        "text/csv",
    )
    c3.download_button(
        tr("Metrics JSON"),
        json_bytes(metrics),
        f"{prefix}_metrics.json",
        "application/json",
    )
    c4.download_button(
        tr("Configuration JSON"),
        json_bytes(config),
        f"{prefix}_configuration.json",
        "application/json",
    )


def render_data_manager() -> None:
    page_header("", "Data", "Download historical prices from Yahoo Finance.")
    st.markdown(
        f'<p class="minimal-note">{tr("Enter symbols and dates. CSV is available only as a fallback.")}</p>',
        unsafe_allow_html=True,
    )
    provider_tab, upload_tab = st.tabs([tr("Yahoo Finance"), tr("CSV fallback")])
    with provider_tab:
        today = pd.Timestamp.today().normalize()
        with st.form("yahoo_download_form"):
            symbols = st.text_input(
                tr("Yahoo ticker symbols"),
                "AAPL, MSFT",
                help=tr(
                    "Comma-separated Yahoo symbols. Examples: AAPL, MSFT, BRK-B, ^GSPC."
                ),
            )
            provider_dates = st.date_input(
                tr("Historical date range"),
                value=((today - pd.DateOffset(years=5)).date(), today.date()),
                max_value=today.date(),
            )
            replace_yahoo = st.checkbox(
                tr("Replace currently loaded data"), value=True, key="replace_yahoo"
            )
            submitted = st.form_submit_button(tr("Download prices"), type="primary")
        if submitted:
            if len(provider_dates) != 2:
                st.error(tr("Choose both a start and end date."))
            else:
                tickers = [item.strip() for item in symbols.split(",") if item.strip()]
                if len(tickers) > 50:
                    st.error(tr("Download at most 50 tickers in one request."))
                else:
                    with st.spinner(tr("Yahoo Finance") + "…"):
                        loaded, reports, errors = download_from_yfinance(
                            tickers, str(provider_dates[0]), str(provider_dates[1])
                        )
                    if loaded:
                        if replace_yahoo:
                            successful = ", ".join(sorted(loaded))
                            replace_loaded_data(
                                loaded, reports, f"Yahoo Finance: {successful}"
                            )
                        else:
                            st.session_state.securities.update(loaded)
                            st.session_state.quality_reports.extend(reports)
                            successful = ", ".join(sorted(loaded))
                            st.session_state.data_source_label = (
                                f"Yahoo Finance: {successful}"
                            )
                        st.success(
                            tr_format(
                                "Downloaded and validated {count} series: {tickers}.",
                                count=len(loaded),
                                tickers=successful,
                            )
                        )
                        for report in reports:
                            if not report.is_valid:
                                st.warning(
                                    tr_format(
                                        "Skipped invalid security {ticker}: {detail}",
                                        ticker=report.ticker,
                                        detail="; ".join(report.errors),
                                    )
                                )
                    if not loaded and errors:
                        st.error(
                            tr(
                                "Yahoo Finance did not return any usable series. The existing data was preserved."
                            )
                        )
                    for error in errors:
                        st.warning(error)

    with upload_tab:
        st.markdown(
            f"*{tr('Use this only for custom data or when Yahoo is unavailable.')}*"
        )
        uploads = st.file_uploader(
            tr("Historical price CSV files"),
            type=["csv"],
            accept_multiple_files=True,
            help=tr(
                "Use one file per ticker or a combined file with a Ticker/Symbol column."
            ),
        )
        replace = st.checkbox(
            tr("Replace currently loaded data"), value=True, key="replace_csv"
        )
        c1, c2 = st.columns([1, 4])
        if c1.button(tr("Load CSV data"), type="primary", disabled=not uploads):
            try:
                loaded, reports = load_csv_sources(uploads)
                if replace:
                    replace_loaded_data(
                        loaded, reports, f"{len(uploads)} uploaded CSV file(s)"
                    )
                else:
                    st.session_state.securities.update(loaded)
                    st.session_state.quality_reports.extend(reports)
                    st.session_state.data_source_label = (
                        f"{len(uploads)} uploaded CSV file(s)"
                    )
                st.success(
                    tr_format(
                        "Loaded {count} valid security series.", count=len(loaded)
                    )
                )
                for report in reports:
                    if not report.is_valid:
                        st.warning(
                            tr_format(
                                "Skipped invalid security {ticker}: {detail}",
                                ticker=report.ticker,
                                detail="; ".join(report.errors),
                            )
                        )
            except DataValidationError as exc:
                st.error(str(exc))
        if c2.button(tr("Restore bundled sample")):
            sample, reports = _load_sample()
            replace_loaded_data(sample, reports, "Bundled synthetic sample")
            st.success(tr("Synthetic sample restored."))

    securities = st.session_state.securities
    st.subheader(tr("Securities"))
    source_label = tr(st.session_state.data_source_label)
    st.caption(f"{tr('Source')}: {source_label}")
    if not securities:
        st.warning(tr("No usable data is loaded."))
        return
    summary_rows = []
    report_map = {report.ticker: report for report in st.session_state.quality_reports}
    for ticker, frame in securities.items():
        report = report_map.get(ticker)
        summary_rows.append(
            {
                "Ticker": ticker,
                "Rows": len(frame),
                "Start": frame["Date"].min().date(),
                "End": frame["Date"].max().date(),
                "Duplicate dates": report.duplicate_dates if report else 0,
                "Invalid dates": report.invalid_dates if report else 0,
                "Nonpositive prices": sum(report.nonpositive_prices.values())
                if report
                else 0,
                "Missing values": sum(report.missing_values.values()) if report else 0,
                "Status": "Ready" if report is None or report.is_valid else "Review",
            }
        )
    plain_table(pd.DataFrame(summary_rows), max_rows=50)
    ticker = st.selectbox(tr("Preview ticker"), sorted(securities))
    plain_table(securities[ticker], max_rows=30)
    selected_report = report_map.get(ticker)
    if selected_report:
        with st.expander(tr("Detailed quality report")):
            st.json(selected_report.to_dict())
    st.download_button(
        tr_format("Download cleaned {ticker}", ticker=ticker),
        securities[ticker].to_csv(index=False).encode("utf-8"),
        f"{ticker}_cleaned.csv",
        "text/csv",
    )


def render_security_explorer() -> None:
    page_header("", "Security", "Price, moving averages, and returns.")
    securities = st.session_state.securities
    if not securities:
        st.warning(tr("Load data in Data Manager first."))
        return
    c1, c2 = st.columns(2)
    ticker = c1.selectbox(tr("Ticker"), sorted(securities), key="explorer_ticker")
    fields = available_price_fields([ticker])
    field = localized_selectbox(c2, "Price field", fields, "explorer_field")
    frame = securities[ticker].dropna(subset=[field]).set_index("Date")
    bounds = st.date_input(
        tr("Analysis range"),
        value=(frame.index.min().date(), frame.index.max().date()),
        min_value=frame.index.min().date(),
        max_value=frame.index.max().date(),
        key="explorer_dates",
    )
    if len(bounds) != 2:
        st.info(tr("Choose both dates."))
        return
    view = frame.loc[pd.Timestamp(bounds[0]) : pd.Timestamp(bounds[1]), [field]].copy()
    periods_text = st.text_input(
        tr("Moving-average periods"),
        "60",
        help=tr("Comma-separated trading-day windows, such as 20, 60, 200"),
    )
    try:
        parsed_periods = [
            int(item.strip()) for item in periods_text.split(",") if item.strip()
        ]
        if any(period <= 0 for period in parsed_periods):
            raise ValueError
        periods = sorted(set(parsed_periods))
    except ValueError:
        periods = [60]
        st.warning(
            tr("Moving-average periods must be positive whole numbers; using 60.")
        )
    for period in periods:
        view[f"MA {period}"] = view[field].rolling(period).mean()
    add_levels = st.checkbox(tr("Add support/resistance levels"))
    levels: list[float] = []
    if add_levels:
        l1, l2 = st.columns(2)
        levels = [
            l1.number_input(tr("Support"), value=float(view[field].quantile(0.25))),
            l2.number_input(tr("Resistance"), value=float(view[field].quantile(0.75))),
        ]
    draw_tools = st.checkbox(
        tr("Enable Plotly line-drawing mode"),
        help=tr(
            "Drawn shapes are visual annotations and are not exported as calculations."
        ),
    )
    chart_view = view.rename(
        columns={
            field: tr(field),
            **{
                f"MA {period}": f"{tr('Moving-average periods')} {period}"
                for period in periods
            },
        }
    )
    st.plotly_chart(
        line_chart(
            chart_view,
            f"{ticker} — {tr(field)}",
            tr("Price"),
            horizontal_lines=levels,
            draw_tools=draw_tools,
        ),
        width="stretch",
        config={
            "displaylogo": False,
            "modeBarButtonsToAdd": ["drawline", "eraseshape"],
        },
    )
    stats = price_statistics(view[field])
    metric_strip(
        stats,
        [
            ("Latest price", "Latest"),
            ("Minimum price", "Minimum"),
            ("Maximum price", "Maximum"),
        ],
    )
    metric_strip(
        stats,
        [
            ("Mean daily return", "Mean daily return"),
            ("Daily volatility", "Daily volatility"),
            ("Annualized volatility", "Ann. volatility"),
        ],
    )
    export = view.copy()
    export["daily_return"] = export[field].pct_change(fill_method=None)
    st.download_button(
        tr("Download explored series"),
        to_csv(export),
        f"{ticker}_{field.replace(' ', '_')}.csv",
        "text/csv",
    )


def _pair_inputs(key_prefix: str = "pair") -> dict[str, Any] | None:
    securities = st.session_state.securities
    tickers = sorted(securities)
    if len(tickers) < 2:
        st.warning(tr("Load at least two securities in Data Manager."))
        return None
    c1, c2, c3 = st.columns(3)
    long_ticker = c1.selectbox(
        tr("Long ticker"), tickers, index=0, key=f"{key_prefix}_long"
    )
    short_options = [ticker for ticker in tickers if ticker != long_ticker]
    short_ticker = c2.selectbox(
        tr("Short ticker"), short_options, index=0, key=f"{key_prefix}_short"
    )
    fields = available_price_fields([long_ticker, short_ticker])
    if not fields:
        st.error(tr("The pair has no common usable price field."))
        return None
    field = localized_selectbox(c3, "Price field", fields, f"{key_prefix}_field")
    start, end = date_bounds([long_ticker, short_ticker], field)
    if start > end:
        st.error(tr("The selected securities have no overlapping valid history."))
        return None
    dates = st.date_input(
        tr("Common date range"),
        value=(start.date(), end.date()),
        min_value=start.date(),
        max_value=end.date(),
        key=f"{key_prefix}_dates",
    )
    if len(dates) != 2:
        st.info(tr("Choose both dates."))
        return None
    return {
        "long": long_ticker,
        "short": short_ticker,
        "field": field,
        "start": dates[0],
        "end": dates[1],
    }


def render_pair_analysis() -> None:
    page_header("", "Pair", "Spread, ratio, correlation, and performance.")
    selected = _pair_inputs()
    if not selected:
        return
    c1, c2, c3, c4 = st.columns(4)
    initial_index = c1.number_input(tr("Initial index"), min_value=1.0, value=100.0)
    long_weight = c2.number_input(
        tr("Long gross weight"), min_value=0.0, max_value=1.0, value=0.5, step=0.05
    )
    short_weight = c3.number_input(
        tr("Short gross weight"), min_value=0.0, max_value=1.0, value=0.5, step=0.05
    )
    rolling = c4.number_input(
        tr("Correlation window"), min_value=2, max_value=252, value=60
    )
    with st.expander(tr("Costs, rebalancing, and capital"), expanded=False):
        x1, x2, x3, x4 = st.columns(4)
        frequency = localized_selectbox(
            x1, "Rebalancing", ["Daily", "Monthly", "Quarterly"], "pair_frequency"
        )
        transaction_bps = x2.number_input(
            tr("Transaction cost (bps)"), min_value=0.0, value=0.0, step=1.0
        )
        borrow_rate = x3.number_input(
            tr("Annual short-borrow cost"),
            min_value=0.0,
            value=0.0,
            step=0.005,
            format="%.3f",
        )
        risk_free = x4.number_input(
            tr("Annual risk-free rate"),
            min_value=0.0,
            value=0.0,
            step=0.005,
            format="%.3f",
        )
        initial_capital = st.number_input(
            tr("Non-rebalanced initial capital"),
            min_value=1.0,
            value=100_000.0,
            step=10_000.0,
        )
    try:
        prices, report = align_price_series(
            st.session_state.securities,
            [selected["long"], selected["short"]],
            selected["field"],
            selected["start"],
            selected["end"],
        )
        pair = pair_calculations(
            prices, selected["long"], selected["short"], initial_index, int(rolling)
        )
        directions = pd.Series({selected["long"]: 1, selected["short"]: -1})
        weights = pd.Series(
            {selected["long"]: long_weight, selected["short"]: short_weight}
        )
        constant = constant_weight_backtest(
            prices,
            directions,
            weights,
            initial_index,
            frequency,
            transaction_bps,
            borrow_rate,
            risk_free,
        )
        allocations = pd.Series(
            {
                selected["long"]: initial_capital * long_weight,
                selected["short"]: initial_capital * short_weight,
            }
        )
        held = non_rebalanced_backtest(
            prices,
            directions,
            allocations,
            initial_capital,
            True,
            transaction_bps,
            borrow_rate,
            risk_free,
        )
    except (ValueError, DataValidationError) as exc:
        st.error(str(exc))
        return
    alignment_caption(report)
    for warning in [*constant.warnings, *held.warnings]:
        st.error(warning)
    st.markdown(
        f'<p class="minimal-note">{tr("Spread assumes equal shares. Ratio shows relative strength, not portfolio return. Constant weights rebalance; held-position weights drift.")}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p class="minimal-note">{tr("A rising ratio generally means the selected long outperformed the selected short over that interval.")}</p>',
        unsafe_allow_html=True,
    )
    normalized = st.toggle(tr("Normalize pair prices to initial index"), value=True)
    price_cols = (
        [f"normalized:{selected['long']}", f"normalized:{selected['short']}"]
        if normalized
        else [f"price:{selected['long']}", f"price:{selected['short']}"]
    )
    pair_prices = pair[price_cols].copy()
    pair_prices.columns = [selected["long"], selected["short"]]
    st.plotly_chart(
        line_chart(
            pair_prices,
            tr("Aligned pair prices"),
            tr("Indexed value") if normalized else tr("Price"),
        ),
        width="stretch",
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        line_chart(
            pair["spread"],
            f"{tr('Spread')}: {selected['long']} − {selected['short']}",
            tr("Dollars per share"),
        ),
        width="stretch",
    )
    c2.plotly_chart(
        line_chart(
            pair["ratio"],
            f"{tr('Ratio')}: {selected['long']} / {selected['short']}",
            tr("Price ratio"),
        ),
        width="stretch",
    )
    c3, c4 = st.columns(2)
    correlation_title = (
        f"{rolling} 日滚动收益相关性"
        if is_chinese()
        else f"Rolling {rolling}-day return correlation"
    )
    c3.plotly_chart(
        line_chart(pair["rolling_correlation"], correlation_title, tr("Correlation")),
        width="stretch",
    )
    performance = pd.DataFrame(
        {
            (
                "恒定权重——成本前" if is_chinese() else "Constant weight — before costs"
            ): constant.calculations["index_before_costs"],
            (
                "恒定权重——成本后" if is_chinese() else "Constant weight — after costs"
            ): constant.calculations["index_after_costs"],
            (
                "非再平衡——成本前" if is_chinese() else "Non-rebalanced — before costs"
            ): held.calculations["index_before_costs"] * initial_index / 100.0,
            (
                "非再平衡——成本后" if is_chinese() else "Non-rebalanced — after costs"
            ): held.calculations["index_after_costs"] * initial_index / 100.0,
        }
    )
    c4.plotly_chart(
        line_chart(performance, tr("Method comparison"), tr("Index")), width="stretch"
    )
    exposure_cols = [
        column for column in held.calculations if column.startswith("exposure_weight:")
    ]
    exposure_chart = held.calculations[exposure_cols].copy()
    exposure_chart.columns = [column.split(":", 1)[1] for column in exposure_cols]
    st.plotly_chart(
        line_chart(
            exposure_chart,
            tr("Non-rebalanced gross exposure weights drift"),
            tr("Share of gross exposure"),
        ),
        width="stretch",
    )
    st.subheader(tr("Constant-weight metrics after costs"))
    metric_strip(
        constant.metrics_after_costs,
        [
            ("total_return", "Total return"),
            ("annualized_return", "Ann. return"),
            ("annualized_volatility", "Ann. volatility"),
            ("maximum_drawdown", "Max drawdown"),
            ("sharpe_ratio", "Sharpe"),
        ],
    )
    pair_corr = (
        pair[[f"return:{selected['long']}", f"return:{selected['short']}"]]
        .corr()
        .iloc[0, 1]
    )
    st.caption(
        tr_format(
            "Full-period pair return correlation: {corr}. Sharpe assumes {rate} annual risk-free rate.",
            corr=f"{pair_corr:.3f}",
            rate=f"{risk_free:.2%}",
        )
    )
    with st.expander(tr("Auditable calculations and exports")):
        combined = pair.join(
            constant.calculations.add_prefix("constant:"), how="left"
        ).join(held.calculations.add_prefix("held:"), how="left")
        plain_table(combined, max_rows=30, include_index=True)
        config = selected | {
            "initial_index": initial_index,
            "weights": weights.to_dict(),
            "initial_capital": initial_capital,
            "allocations": allocations.to_dict(),
            "fractional_shares": True,
            "frequency": frequency,
            "transaction_cost_bps": transaction_bps,
            "annual_borrow_rate": borrow_rate,
            "risk_free_rate": risk_free,
        }
        metrics = {
            "constant_before_costs": constant.metrics_before_costs,
            "constant_after_costs": constant.metrics_after_costs,
            "held_before_costs": held.metrics_before_costs,
            "held_after_costs": held.metrics_after_costs,
            "pair_return_correlation": pair_corr,
        }
        render_downloads("pair", prices, combined, metrics, config)
    st.session_state.last_analysis = {
        "prices": prices,
        "constant": constant,
        "held": held,
        "config": selected,
        "name": f"{selected['long']} / {selected['short']}",
        "held_index_scale": initial_index / 100.0,
    }


def default_holdings() -> pd.DataFrame:
    tickers = sorted(st.session_state.securities)
    directions = [tr("Long"), tr("Short")] * 10
    selected = tickers[:4]
    weight = 100.0 / len(selected) if selected else 0.0
    allocation = 100_000.0 / len(selected) if selected else 0.0
    rows = []
    for i, ticker in enumerate(selected):
        rows.append(
            {
                "Ticker": ticker,
                "Direction": directions[i],
                "Gross Weight %": weight,
                "Initial Allocation $": allocation,
            }
        )
    return pd.DataFrame(rows)


def render_portfolio_builder() -> None:
    page_header("", "Portfolio", "Build and compare long–short methods.")
    if not st.session_state.securities:
        st.warning(tr("Load data in Data Manager first."))
        return
    if "portfolio_editor" not in st.session_state:
        st.session_state.portfolio_editor = default_holdings()
    else:
        editor = st.session_state.portfolio_editor.copy()
        editor = editor.loc[
            editor["Ticker"].astype(str).isin(st.session_state.securities)
        ].reset_index(drop=True)
        if editor.empty:
            editor = default_holdings()
        if "Direction" in editor:
            editor["Direction"] = editor["Direction"].replace(
                {
                    "Long": tr("Long"),
                    "Short": tr("Short"),
                    "多头": tr("Long"),
                    "空头": tr("Short"),
                }
            )
        st.session_state.portfolio_editor = editor
    edited = st.data_editor(
        st.session_state.portfolio_editor,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "Ticker": st.column_config.SelectboxColumn(
                tr("Ticker"), options=sorted(st.session_state.securities), required=True
            ),
            "Direction": st.column_config.SelectboxColumn(
                tr("Direction"), options=[tr("Long"), tr("Short")], required=True
            ),
            "Gross Weight %": st.column_config.NumberColumn(
                tr("Gross Weight %"), min_value=0.0, max_value=100.0, format="%.2f"
            ),
            "Initial Allocation $": st.column_config.NumberColumn(
                tr("Initial Allocation $"), min_value=0.0, format="$%.2f"
            ),
        },
        key=f"portfolio_table_{st.session_state.language}",
    )
    st.session_state.portfolio_editor = edited
    if len(edited) > 20:
        st.error(
            tr(
                "The educational builder supports up to 20 positions. Remove extra rows."
            )
        )
        return
    if edited.empty:
        st.info(tr("Add at least one holding."))
        return
    if edited["Ticker"].duplicated().any():
        st.error(tr("Each ticker may appear only once in a portfolio."))
        return
    c1, c2, c3, c4 = st.columns(4)
    initial_capital = c1.number_input(
        tr("Initial capital"),
        min_value=1.0,
        value=100_000.0,
        step=10_000.0,
        key="builder_capital",
    )
    fractional = c2.toggle(tr("Fractional shares"), value=True)
    frequency = localized_selectbox(
        c3, "Rebalancing", ["Daily", "Monthly", "Quarterly"], "builder_frequency"
    )
    risk_free = c4.number_input(
        tr("Risk-free rate"),
        min_value=0.0,
        value=0.0,
        step=0.005,
        format="%.3f",
        key="builder_rf",
    )
    cost1, cost2 = st.columns(2)
    transaction_bps = cost1.number_input(
        tr("Transaction cost (bps)"), min_value=0.0, value=0.0, key="builder_tx"
    )
    borrow_rate = cost2.number_input(
        tr("Annual short-borrow cost"),
        min_value=0.0,
        value=0.0,
        step=0.005,
        format="%.3f",
        key="builder_borrow",
    )
    tickers = edited["Ticker"].astype(str).tolist()
    fields = available_price_fields(tickers)
    if not fields:
        st.error(tr("The holdings have no common usable price field."))
        return
    field = localized_selectbox(st, "Price field", fields, "builder_field")
    common_start, common_end = date_bounds(tickers, field)
    if common_start > common_end:
        st.error(tr("The selected securities have no overlapping valid history."))
        return
    dates = st.date_input(
        tr("Portfolio date range"),
        (common_start.date(), common_end.date()),
        min_value=common_start.date(),
        max_value=common_end.date(),
        key="builder_dates",
    )
    if len(dates) != 2:
        st.info(tr("Choose both dates."))
        return
    try:
        prices, report = align_price_series(
            st.session_state.securities, tickers, field, dates[0], dates[1]
        )
        direction = pd.Series(
            np.where(edited["Direction"].isin(["Long", "多头"]), 1, -1), index=tickers
        )
        weights = pd.Series(
            edited["Gross Weight %"].astype(float).values / 100.0, index=tickers
        )
        allocations = pd.Series(
            edited["Initial Allocation $"].astype(float).values, index=tickers
        )
        constant = constant_weight_backtest(
            prices,
            direction,
            weights,
            100.0,
            frequency,
            transaction_bps,
            borrow_rate,
            risk_free,
        )
        held = non_rebalanced_backtest(
            prices,
            direction,
            allocations,
            initial_capital,
            fractional,
            transaction_bps,
            borrow_rate,
            risk_free,
        )
    except (ValueError, DataValidationError) as exc:
        st.error(str(exc))
        return
    alignment_caption(report)
    if len(prices) < 30:
        st.warning(
            tr(
                "Fewer than 30 common observations remain; annualized results may be unavailable or unstable."
            )
        )
    for warning in [*constant.warnings, *held.warnings]:
        st.error(warning)
    if transaction_bps > 0 or borrow_rate > 0:
        comparison = pd.DataFrame(
            {
                (
                    "恒定权重——成本前"
                    if is_chinese()
                    else "Constant weight — before costs"
                ): constant.calculations["index_before_costs"],
                (
                    "恒定权重——成本后"
                    if is_chinese()
                    else "Constant weight — after costs"
                ): constant.calculations["index_after_costs"],
                (
                    "非再平衡——成本前"
                    if is_chinese()
                    else "Non-rebalanced — before costs"
                ): held.calculations["index_before_costs"],
                (
                    "非再平衡——成本后"
                    if is_chinese()
                    else "Non-rebalanced — after costs"
                ): held.calculations["index_after_costs"],
            }
        )
    else:
        comparison = pd.DataFrame(
            {
                tr("Constant weight"): constant.calculations["index_after_costs"],
                tr("Non-rebalanced"): held.calculations["index_after_costs"],
            }
        )
    st.plotly_chart(
        line_chart(
            comparison,
            tr("Portfolio method comparison — after costs"),
            tr("Index (100 = start)"),
        ),
        width="stretch",
    )
    m1, m2 = st.columns(2)
    with m1:
        st.subheader(tr("Constant weight"))
        metric_strip(
            constant.metrics_after_costs,
            [
                ("total_return", "Total return"),
                ("annualized_volatility", "Ann. volatility"),
                ("maximum_drawdown", "Max drawdown"),
            ],
        )
    with m2:
        st.subheader(tr("Non-rebalanced"))
        metric_strip(
            held.metrics_after_costs,
            [
                ("total_return", "Total return"),
                ("annualized_volatility", "Ann. volatility"),
                ("maximum_drawdown", "Max drawdown"),
            ],
        )
    st.subheader(tr("Held-position holdings at latest date"))
    plain_table(held.holdings, max_rows=20)
    with st.expander(tr("Constant-weight holdings and full audit table")):
        plain_table(constant.holdings, max_rows=20)
        combined = constant.calculations.add_prefix("constant:").join(
            held.calculations.add_prefix("held:")
        )
        plain_table(combined, max_rows=30, include_index=True)
        config = {
            "holdings": edited.to_dict("records"),
            "field": field,
            "start": dates[0],
            "end": dates[1],
            "initial_capital": initial_capital,
            "fractional_shares": fractional,
            "rebalancing": frequency,
            "transaction_cost_bps": transaction_bps,
            "annual_borrow_rate": borrow_rate,
            "risk_free_rate": risk_free,
        }
        metrics = {
            "constant_before_costs": constant.metrics_before_costs,
            "constant_after_costs": constant.metrics_after_costs,
            "held_before_costs": held.metrics_before_costs,
            "held_after_costs": held.metrics_after_costs,
        }
        render_downloads("portfolio", prices, combined, metrics, config)
    st.session_state.last_analysis = {
        "prices": prices,
        "constant": constant,
        "held": held,
        "config": config,
        "name": "Custom portfolio",
        "held_index_scale": 1.0,
    }


def render_method_comparison() -> None:
    page_header("", "Comparison", "Rebalanced and held-position results.")
    analysis = st.session_state.get("last_analysis")
    if analysis is None:
        tickers = sorted(st.session_state.securities)
        if len(tickers) < 2:
            st.warning(tr("Run a pair or portfolio analysis first."))
            return
        fields = available_price_fields(tickers[:2])
        if not fields:
            st.warning(tr("The pair has no common usable price field."))
            return
        try:
            prices, _ = align_price_series(
                st.session_state.securities, tickers[:2], fields[0]
            )
        except DataValidationError as exc:
            st.error(str(exc))
            return
        direction = pd.Series({tickers[0]: 1, tickers[1]: -1})
        constant = constant_weight_backtest(
            prices, direction, {tickers[0]: 0.5, tickers[1]: 0.5}
        )
        held = non_rebalanced_backtest(
            prices, direction, {tickers[0]: 50_000, tickers[1]: 50_000}
        )
        analysis = {
            "prices": prices,
            "constant": constant,
            "held": held,
            "name": f"Sample {tickers[0]} / {tickers[1]}",
            "held_index_scale": 1.0,
        }
    constant, held = analysis["constant"], analysis["held"]
    held_index_scale = float(analysis.get("held_index_scale", 1.0))
    st.caption(tr_format("Current analysis: {name}", name=analysis["name"]))
    comparison = pd.DataFrame(
        {
            (
                "恒定权重——成本前" if is_chinese() else "Constant weight — before costs"
            ): constant.calculations["index_before_costs"],
            (
                "恒定权重——成本后" if is_chinese() else "Constant weight — after costs"
            ): constant.calculations["index_after_costs"],
            (
                "非再平衡——成本前" if is_chinese() else "Non-rebalanced — before costs"
            ): held.calculations["index_before_costs"] * held_index_scale,
            (
                "非再平衡——成本后" if is_chinese() else "Non-rebalanced — after costs"
            ): held.calculations["index_after_costs"] * held_index_scale,
        }
    )
    st.plotly_chart(
        line_chart(
            comparison, tr("One history, different portfolio mechanics"), tr("Index")
        ),
        width="stretch",
    )
    rows = []
    for method, metrics in [
        (tr("Constant weight"), constant.metrics_after_costs),
        (tr("Non-rebalanced"), held.metrics_after_costs),
    ]:
        rows.append({tr("Method"): method, **metrics})
    plain_table(pd.DataFrame(rows), max_rows=10)
    st.markdown(
        f'<p class="minimal-note">{tr("Constant weight follows a target allocation. Non-rebalanced holds the initial shares. Neither is a forecast.")}</p>',
        unsafe_allow_html=True,
    )


def render_help() -> None:
    page_header("", "Help", "Formulas and assumptions.")
    with st.expander(tr("Formulas"), expanded=True):
        st.latex(r"r_{i,t}=P_{i,t}/P_{i,t-1}-1")
        st.latex(r"r_{p,t}=\sum_i d_i w_i r_{i,t},\qquad I_t=I_{t-1}(1+r_{p,t})")
        st.latex(r"q_i=A_i/P_{i,0},\qquad E_t=C_0+\sum_i d_i q_i(P_{i,t}-P_{i,0})")
    with st.expander(tr("Costs")):
        st.markdown(
            tr(
                "Opening transaction cost uses actual gross opening exposure. Rebalance cost uses traded absolute turnover at the rebalance close. Short-borrow cost accrues for each observed holding interval at the annual rate divided by 252, using start-of-interval short exposure."
            )
        )
    with st.expander(tr("Limits")):
        if is_chinese():
            st.markdown("""
            - 历史结果不能预测未来表现。
            - 复权与未复权价格可能产生不同结果。
            - 恒定权重会再平衡；持有仓位的权重会漂移。
            - 非再平衡指数衡量持有期盈亏；权重漂移后，中间时点的涨跌不再是纯粹的多空相对表现。
            - 空头损失可能很大。
            - 税费、流动性、买卖价差、滑点、市场冲击和融资可能未完整体现。
            - 股息取决于所选价格字段；融券可得性、公司行动和汇率转换可能未完整体现。
            - 模型不包含现金抵押利息、保证金规则或强制平仓机制。
            - 不生成预测、信号、订单或建议。
            """)
        else:
            st.markdown("""
            - Historical results do not predict future performance.
            - Adjusted and unadjusted prices can produce different results.
            - Constant weights rebalance; held-position weights drift.
            - The non-rebalanced index measures holding-period P/L; after weights drift, intermediate changes are not a pure measure of long-versus-short relative performance.
            - Short losses can be very large.
            - Taxes, liquidity, bid/ask spreads, slippage, market impact, and financing may be incomplete.
            - Dividends depend on the chosen price field; borrow availability, corporate actions, and currency conversion may be incomplete.
            - Cash-collateral interest, margin rules, and forced liquidation are not modeled.
            - No forecasts, signals, orders, or recommendations are produced.
            """)
    st.markdown(f"*{tr('Education and research only. Not investment advice.')}*")


with st.sidebar:
    language = st.selectbox(
        "语言 / Language",
        ["zh", "en"],
        index=0,
        format_func=lambda value: "简体中文" if value == "zh" else "English",
        key="language",
    )
    st.header(tr("Long–Short"))
    page_widget_key = f"page_{language}"
    page_options = [tr(PAGE_LABELS[page_id]) for page_id in PAGES]
    page_from_label = {tr(PAGE_LABELS[page_id]): page_id for page_id in PAGES}
    if page_widget_key not in st.session_state:
        current_page = st.session_state.get("current_page", "data")
        st.session_state[page_widget_key] = tr(PAGE_LABELS[current_page])
    page_label = st.radio(
        "Workflow",
        page_options,
        label_visibility="collapsed",
        key=page_widget_key,
    )
    page = page_from_label[page_label]
    st.session_state.current_page = page
    loaded_text = (
        f"已加载 {len(st.session_state.securities)} 只证券"
        if is_chinese()
        else f"{len(st.session_state.securities)} securities loaded"
    )
    st.caption(loaded_text)

{
    "data": render_data_manager,
    "security": render_security_explorer,
    "pair": render_pair_analysis,
    "portfolio": render_portfolio_builder,
    "comparison": render_method_comparison,
    "help": render_help,
}[page]()
