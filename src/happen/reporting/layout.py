"""Original duplication-matrix layouts, shared without importing stage packages."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go


def compute_blocks(files: pd.DataFrame, by: str) -> list[dict[str, Any]]:
    vals = files[by].astype(str).tolist()
    blocks: list[dict[str, Any]] = []
    if not vals:
        return blocks
    start = 0
    last = vals[0]
    for i, val in enumerate(vals[1:], start=1):
        if val != last:
            blocks.append({"start": start, "end": i - 1, "value": last})
            start = i
            last = val
    blocks.append({"start": start, "end": len(vals) - 1, "value": last})
    return blocks


def add_ruler_shapes_and_labels(
    fig: go.Figure,
    blocks: list[dict[str, Any]],
    y0: float,
    y1: float,
    fillcolor: str,
    text_color: str,
    show_text: bool,
    min_block_len_for_text: int,
):
    for blk in blocks:
        x0 = blk["start"] - 0.5
        x1 = blk["end"] + 0.5
        fig.add_shape(
            type="rect",
            xref="x",
            x0=x0,
            x1=x1,
            yref="paper",
            y0=y0,
            y1=y1,
            line=dict(color=fillcolor, width=0.5),
            fillcolor=fillcolor,
            opacity=0.18,
            layer="above",
        )
        if show_text and (blk["end"] - blk["start"] + 1) >= min_block_len_for_text:
            cx = (blk["start"] + blk["end"]) / 2
            fig.add_annotation(
                xref="x",
                x=cx,
                yref="paper",
                y=(y0 + y1) / 2,
                text=str(blk["value"]),
                showarrow=False,
                font=dict(size=11, color=text_color),
                align="center",
                yanchor="middle",
            )


def add_divider_lines(
    fig: go.Figure, blocks: list[dict[str, Any]], n: int, color: str, width: float
):
    for blk in blocks:
        pos = blk["start"] - 0.5
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=-0.5,
            x1=n - 0.5,
            y0=pos,
            y1=pos,
            line=dict(color=color, width=width),
            layer="below",
        )
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=pos,
            x1=pos,
            y0=-0.5,
            y1=n - 0.5,
            line=dict(color=color, width=width),
            layer="below",
        )


def draw_horizontal_dataset_brackets(
    fig,
    ds_blocks,
    y_pad_units=0.0,
    tick_len_units=0.8,
    line_color="#425a78",
    text_color="#1f334a",
):
    y = -0.5 + y_pad_units
    y_tick0 = y - tick_len_units / 2
    y_tick1 = y + tick_len_units / 2
    for blk in ds_blocks:
        x0 = blk["start"] - 0.5
        x1 = blk["end"] + 0.5
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x0,
            x1=x1,
            y0=y,
            y1=y,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x0,
            x1=x0,
            y0=y_tick0,
            y1=y_tick1,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x1,
            x1=x1,
            y0=y_tick0,
            y1=y_tick1,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        cx = (x0 + x1) / 2
        fig.add_annotation(
            xref="x",
            yref="y",
            x=cx,
            y=y - tick_len_units * 0.55,
            text=str(blk["value"]),
            showarrow=False,
            font=dict(size=11, color=text_color),
            textangle=-90,
            yanchor="bottom",
            align="center",
            bgcolor="rgba(255,255,255,0.6)",
        )


def draw_vertical_dataset_brackets(
    fig,
    ds_blocks,
    x_pad_units=0.0,
    tick_len_units=0.8,
    line_color="#425a78",
    text_color="#1f334a",
):
    x = -0.5 + x_pad_units
    x_tick0 = x - tick_len_units / 2
    x_tick1 = x + tick_len_units / 2
    for blk in ds_blocks:
        y0 = blk["start"] - 0.5
        y1 = blk["end"] + 0.5
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x,
            x1=x,
            y0=y0,
            y1=y1,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x_tick0,
            x1=x_tick1,
            y0=y0,
            y1=y0,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        fig.add_shape(
            type="line",
            xref="x",
            yref="y",
            x0=x_tick0,
            x1=x_tick1,
            y0=y1,
            y1=y1,
            line=dict(color=line_color, width=1.2),
            layer="above",
        )
        cy = (y0 + y1) / 2
        fig.add_annotation(
            xref="x",
            yref="y",
            x=x - tick_len_units * 0.55,
            y=cy,
            text=str(blk["value"]),
            showarrow=False,
            font=dict(size=11, color=text_color),
            xanchor="right",
            align="center",
            bgcolor="rgba(255,255,255,0.6)",
        )


def build_file_figure(
    files: pd.DataFrame,
    modality: str,
    buckets: dict[str, dict[str, list[Any]]],
    marker_size_px: int = 5,
    opacity: float = 1.0,
) -> go.Figure:
    n = len(files)
    fig = go.Figure()

    hovertemplate = (
        "<b>Category: %{customdata[2]}</b><br>"
        "<span style='font-family:monospace'>A: Dataset = %{customdata[3]}, Subject ID = %{customdata[4]}, Session ID = %{customdata[5]}<br>"
        "<span style='font-family:monospace'>B: Dataset = %{customdata[6]}, Subject ID = %{customdata[7]}, Session ID = %{customdata[8]}<br>"
        "<span style='font-family:monospace'>A: %{customdata[9]}</span><br>"
        "<span style='font-family:monospace'>B: %{customdata[10]}</span><br>"
        # "<span style='font-family:monospace'>A: %{customdata[11]}</span><br>"
        # "<span style='font-family:monospace'>B: %{customdata[12]}</span><br>"
        "<extra></extra>"
    )

    COLOR_MAP = {
        "across_datasets": "#d62728",
        "across_subjects": "#ffdd00",
        "across_sessions": "#2ca02c",
        "within_session": "#000000",
    }

    for cat in [
        "across_datasets",
        "across_subjects",
        "across_sessions",
        "within_session",
    ]:
        data = buckets[cat]
        if not data["x"]:
            continue
        trace_kwargs = dict(
            x=data["x"],
            y=data["y"],
            mode="markers",
            name=cat,
            marker=dict(color=COLOR_MAP[cat], size=marker_size_px),
            opacity=opacity,
        )
        trace_kwargs.update(customdata=data["custom"], hovertemplate=hovertemplate)
        fig.add_trace(go.Scattergl(**trace_kwargs))

    fig.update_xaxes(
        range=[-0.5, n - 0.5],
        showgrid=False,
        zeroline=False,
        showticklabels=False,
    )
    fig.update_yaxes(
        range=[-0.5, n - 0.5],
        autorange="reversed",
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        scaleanchor="x",
        scaleratio=1,
    )

    add_divider_lines(
        fig, compute_blocks(files, "dataset"), n, color="#cccccc", width=0.6
    )
    ds_blocks = compute_blocks(files, "dataset")
    draw_horizontal_dataset_brackets(
        fig, ds_blocks, y_pad_units=0.0, tick_len_units=0.8
    )
    draw_vertical_dataset_brackets(fig, ds_blocks, x_pad_units=0.0, tick_len_units=0.8)

    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=-0.5,
        x1=n - 0.5,
        y0=-0.5,
        y1=n - 0.5,
        line=dict(color="#bbbbbb", width=1.0),
        layer="below",
    )
    fig.update_layout(
        autosize=True,
        title=f"Files×Files Duplicate Map — modality={modality} (only lower-triangle)",
        legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=10, r=10, t=80, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        dragmode="pan",
        uirevision=True,
    )
    return fig


def build_subject_figure(
    subjects: pd.DataFrame,
    modality: str,
    buckets: dict[str, dict[str, list[Any]]],
    marker_size_px: int = 5,
    opacity: float = 1.0,
) -> go.Figure:
    n = len(subjects)
    fig = go.Figure()

    hovertemplate = (
        "<b>Category: %{customdata[2]}</b><br>"
        "<span style='font-family:monospace'>A: Dataset = %{customdata[3]}, Subject ID = %{customdata[4]}<br>"
        "<span style='font-family:monospace'>B: Dataset = %{customdata[5]}, Subject ID = %{customdata[6]}<br>"
        "<extra></extra>"
    )

    COLOR_MAP = {
        "across_datasets": "#d62728",
        "within_dataset": "#ffdd00",
    }

    for cat in [
        "across_datasets",
        "within_dataset",
    ]:
        data = buckets[cat]
        if not data["x"]:
            continue

        trace_kwargs = dict(
            x=data["x"],
            y=data["y"],
            mode="markers",
            name="across_subjects" if cat == "within_dataset" else cat,
            marker=dict(color=COLOR_MAP[cat], size=marker_size_px),
            opacity=opacity,
        )
        trace_kwargs.update(customdata=data["custom"], hovertemplate=hovertemplate)
        fig.add_trace(go.Scattergl(**trace_kwargs))

    fig.update_xaxes(
        range=[-0.5, n - 0.5],
        showgrid=False,
        zeroline=False,
        showticklabels=False,
    )
    fig.update_yaxes(
        range=[-0.5, n - 0.5],
        autorange="reversed",
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        scaleanchor="x",
        scaleratio=1,
    )

    add_divider_lines(
        fig,
        compute_blocks(subjects, "dataset"),
        n,
        color="#cccccc",
        width=0.6,
    )
    ds_blocks = compute_blocks(subjects, "dataset")
    draw_horizontal_dataset_brackets(
        fig,
        ds_blocks,
        y_pad_units=0.0,
        tick_len_units=0.8,
    )
    draw_vertical_dataset_brackets(
        fig,
        ds_blocks,
        x_pad_units=0.0,
        tick_len_units=0.8,
    )

    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=-0.5,
        x1=n - 0.5,
        y0=-0.5,
        y1=n - 0.5,
        line=dict(color="#bbbbbb", width=1.0),
        layer="below",
    )
    fig.update_layout(
        autosize=True,
        title=f"Subjects×Subjects Duplicate Map — modality={modality} (only lower-triangle)",
        legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=10, r=10, t=80, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        dragmode="pan",
        uirevision=True,
    )
    return fig
