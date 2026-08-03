import base64
import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


def test_every_streamlit_page_renders_without_exceptions():
    pages = [
        "数据",
        "个股",
        "配对",
        "组合",
        "对比",
        "帮助",
    ]
    app = AppTest.from_file("app.py", default_timeout=45).run()
    for page in pages:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (
            f"{page}: {[exception.message for exception in app.exception]}"
        )


def test_language_switch_renders_every_english_page():
    pages = ["Data", "Security", "Pair", "Portfolio", "Comparison", "Help"]
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert app.sidebar.selectbox[0].value == "zh"
    app.sidebar.selectbox[0].set_value("en").run()
    for page in pages:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (
            f"{page}: {[exception.message for exception in app.exception]}"
        )


def test_comparison_supports_close_only_data():
    dates = pd.bdate_range("2024-01-01", periods=10)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.session_state["securities"] = {
        "A": pd.DataFrame({"Date": dates, "Close": range(100, 110)}),
        "B": pd.DataFrame({"Date": dates, "Close": range(50, 60)}),
    }
    app.session_state["quality_reports"] = []
    app.session_state["last_analysis"] = None
    app.sidebar.radio[0].set_value("对比").run()
    assert not app.exception


def test_stale_portfolio_rows_are_removed_when_universe_changes():
    dates = pd.bdate_range("2024-01-01", periods=10)
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.session_state["securities"] = {
        "AAPL": pd.DataFrame({"Date": dates, "Adjusted Close": range(100, 110)}),
        "MSFT": pd.DataFrame({"Date": dates, "Adjusted Close": range(200, 210)}),
    }
    app.session_state["quality_reports"] = []
    app.session_state["portfolio_editor"] = pd.DataFrame(
        {
            "Ticker": ["ALPHA", "BETA"],
            "Direction": ["多头", "空头"],
            "Gross Weight %": [50.0, 50.0],
            "Initial Allocation $": [50_000.0, 50_000.0],
        }
    )
    app.sidebar.radio[0].set_value("组合").run()
    assert not app.exception
    assert set(app.session_state["portfolio_editor"]["Ticker"]) == {"AAPL", "MSFT"}
    assert set(app.session_state["portfolio_editor"]["Direction"]) == {"多头", "空头"}
    assert app.session_state["portfolio_editor"]["Gross Weight %"].sum() == 100


def test_pair_page_handles_nonoverlapping_histories_without_exception():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.session_state["securities"] = {
        "A": pd.DataFrame(
            {
                "Date": pd.bdate_range("2023-01-01", periods=3),
                "Close": [100, 101, 102],
            }
        ),
        "B": pd.DataFrame(
            {
                "Date": pd.bdate_range("2024-01-01", periods=3),
                "Close": [50, 51, 52],
            }
        ),
    }
    app.session_state["quality_reports"] = []
    app.sidebar.radio[0].set_value("配对").run()
    assert not app.exception
    assert app.error


def test_security_page_displays_price_and_return_statistics_in_chinese():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("个股").run()
    labels = {metric.label for metric in app.metric}
    assert {"最新", "最低", "最高", "日均收益率", "日波动率", "年化波动率"} <= labels


def test_pair_page_explains_ratio_direction_in_both_languages():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("配对").run()
    assert any("比率上升" in markdown.value for markdown in app.markdown)
    app.sidebar.selectbox[0].set_value("en").run()
    app.sidebar.radio[0].set_value("Pair").run()
    assert any("A rising ratio" in markdown.value for markdown in app.markdown)


def test_method_comparison_preserves_custom_pair_index_baseline():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("配对").run()
    app.number_input[0].set_value(250.0).run()
    assert app.session_state["last_analysis"]["held_index_scale"] == 2.5
    app.sidebar.radio[0].set_value("对比").run()
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert len(spec["data"]) == 4
    first_values = [
        np.frombuffer(base64.b64decode(trace["y"]["bdata"]), dtype=trace["y"]["dtype"])[
            0
        ]
        for trace in spec["data"]
    ]
    assert first_values == pytest.approx([250.0] * 4)


def test_one_day_moving_average_is_valid_and_negative_period_falls_back():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("个股").run()
    app.text_input[0].set_value("1").run()
    assert not app.exception
    assert not app.warning
    app.text_input[0].set_value("-1").run()
    assert not app.exception
    assert any("正整数" in warning.value for warning in app.warning)


def test_portfolio_page_shows_before_and_after_paths_when_costs_are_enabled():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("组合").run()
    without_costs = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert len(without_costs["data"]) == 2
    app.number_input[2].set_value(5.0).run()
    with_costs = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert len(with_costs["data"]) == 4
    assert {trace["name"] for trace in with_costs["data"]} == {
        "恒定权重——成本前",
        "恒定权重——成本后",
        "非再平衡——成本前",
        "非再平衡——成本后",
    }


def test_portfolio_builder_accepts_twenty_positions():
    dates = pd.bdate_range("2024-01-01", periods=40)
    tickers = [f"T{i:02d}" for i in range(20)]
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.session_state["securities"] = {
        ticker: pd.DataFrame(
            {
                "Date": dates,
                "Adjusted Close": np.linspace(100 + index, 110 + index, len(dates)),
            }
        )
        for index, ticker in enumerate(tickers)
    }
    app.session_state["quality_reports"] = []
    app.session_state["portfolio_editor"] = pd.DataFrame(
        {
            "Ticker": tickers,
            "Direction": ["多头" if index % 2 == 0 else "空头" for index in range(20)],
            "Gross Weight %": [5.0] * 20,
            "Initial Allocation $": [5_000.0] * 20,
        }
    )
    app.sidebar.radio[0].set_value("组合").run()
    assert not app.exception
    assert not app.error
    assert len(app.session_state["last_analysis"]["held"].holdings) == 20
