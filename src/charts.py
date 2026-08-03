"""Small Plotly chart factories shared by Streamlit pages."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import plotly.graph_objects as go

DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def line_chart(
    data: pd.DataFrame | pd.Series,
    title: str,
    y_title: str,
    columns: Iterable[str] | None = None,
    horizontal_lines: Iterable[float] | None = None,
    draw_tools: bool = False,
    x_title: str = "Date",
    legend_title: str = "Series",
) -> go.Figure:
    frame = data.to_frame() if isinstance(data, pd.Series) else data
    selected = list(columns) if columns is not None else list(frame.columns)
    figure = go.Figure()
    for index, column in enumerate(selected):
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[column],
                mode="lines",
                name=str(column),
                line={
                    "width": 2,
                    "color": "#000000",
                    "dash": DASHES[index % len(DASHES)],
                },
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.4f}<extra>%{fullData.name}</extra>",
            )
        )
    for value in horizontal_lines or []:
        figure.add_hline(y=value, line_dash="dash", line_color="#000000")
    figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"color": "#000000"},
        legend_title_text=legend_title,
        margin={"l": 45, "r": 20, "t": 60, "b": 45},
        dragmode="drawline" if draw_tools else "zoom",
    )
    figure.update_xaxes(
        rangeslider_visible=False, tickformat="%Y-%m", showgrid=False, zeroline=False
    )
    figure.update_yaxes(showgrid=False, zeroline=False)
    if draw_tools:
        figure.update_layout(newshape={"line": {"color": "#000000", "width": 2}})
    return figure
