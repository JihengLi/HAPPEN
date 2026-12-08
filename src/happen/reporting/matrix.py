"""Shared, offline duplication matrices for scans and subject records."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

SCAN_COLUMNS = ("dataset", "subject_id", "session_id", "candidate", "resolved_path")
SUBJECT_COLUMNS = ("dataset", "subject_id")
RELATION_COLORS = {
    "across_datasets": "#d62728",
    "across_subjects": "#ffdd00",
    "across_sessions": "#2ca02c",
    "within_session": "#000000",
}
RELATION_LABELS = {
    "across_datasets": "Across datasets",
    "across_subjects": "Across subjects",
    "across_sessions": "Across sessions",
    "within_session": "Within session",
}
TYPE_LABELS = {"exact": "Exact duplication", "near": "Near duplication"}


def _clean_frame(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    missing = set(columns).difference(frame.columns)
    if missing and not frame.empty:
        raise ValueError(f"Matrix input is missing columns: {sorted(missing)}")
    result = frame.reindex(columns=columns).fillna("").astype(str)
    for column in columns:
        if column.startswith(("dataset", "subject_id", "session_id")):
            result[column] = result[column].str.strip()
    return result


def _natural_number(value: str) -> int:
    match = re.search(r"\d+", value)
    return int(match.group()) if match else 10**9


def _sorted_records(records: set[tuple[str, ...]]) -> list[tuple[str, ...]]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record[0]] = counts.get(record[0], 0) + 1
    datasets = sorted(counts, key=lambda item: (counts[item], item.casefold(), item))
    ranks = {dataset: index for index, dataset in enumerate(datasets)}

    def key(record: tuple[str, ...]) -> tuple:
        order = (ranks[record[0]], _natural_number(record[1]), record[1])
        if len(record) > 2:
            order += (_natural_number(record[2]), record[2], *record[3:])
        return order

    return sorted(records, key=key)


def _relationship(a: tuple[str, ...], b: tuple[str, ...]) -> str:
    if a[0] != b[0]:
        return "across_datasets"
    if a[1] != b[1]:
        return "across_subjects"
    if len(a) > 2 and a[2] and b[2] and a[2] != b[2]:
        return "across_sessions"
    # Preserve the existing exact report's convention when session metadata is absent.
    return "within_session"


def _add_dataset_rulers(fig: go.Figure, records: list[tuple[str, ...]]) -> None:
    if not records:
        return
    blocks: list[tuple[int, int, str]] = []
    start = 0
    for index in range(1, len(records) + 1):
        if index == len(records) or records[index][0] != records[start][0]:
            blocks.append((start, index - 1, records[start][0]))
            start = index
    n = len(records)
    for first, last, dataset in blocks:
        lower, upper = first - 0.5, last + 0.5
        center = (first + last) / 2
        if first:
            fig.add_shape(
                type="line",
                x0=lower,
                x1=lower,
                y0=-0.5,
                y1=n - 0.5,
                line={"color": "#cccccc", "width": 0.6},
                layer="below",
            )
            fig.add_shape(
                type="line",
                y0=lower,
                y1=lower,
                x0=-0.5,
                x1=n - 0.5,
                line={"color": "#cccccc", "width": 0.6},
                layer="below",
            )
        fig.add_shape(
            type="line",
            xref="x",
            yref="paper",
            x0=lower,
            x1=upper,
            y0=1,
            y1=1,
            line={"color": "#425a78", "width": 1.2},
        )
        fig.add_shape(
            type="line",
            xref="paper",
            yref="y",
            x0=0,
            x1=0,
            y0=lower,
            y1=upper,
            line={"color": "#425a78", "width": 1.2},
        )
        for edge in (lower, upper):
            fig.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=edge,
                x1=edge,
                y0=1,
                y1=1.012,
                line={"color": "#425a78", "width": 1.2},
            )
            fig.add_shape(
                type="line",
                xref="paper",
                yref="y",
                x0=-0.005,
                x1=0,
                y0=edge,
                y1=edge,
                line={"color": "#425a78", "width": 1.2},
            )
        fig.add_annotation(
            xref="x",
            yref="paper",
            x=center,
            y=1.015,
            text=escape(dataset),
            showarrow=False,
            textangle=-45,
            xanchor="left",
            yanchor="bottom",
            font={"size": 11, "color": "#1f334a"},
        )
        fig.add_annotation(
            xref="paper",
            yref="y",
            x=-0.012,
            y=center,
            text=escape(dataset),
            showarrow=False,
            xanchor="right",
            font={"size": 11, "color": "#1f334a"},
        )


def _build_figure(
    records: list[tuple[str, ...]],
    links: list[tuple[tuple[str, ...], tuple[str, ...], str, str]],
    modality: str,
    scope: str,
    marker_size_px: int,
    opacity: float,
) -> go.Figure:
    is_subject = scope == "near"
    types = ["exact", "near"] if scope == "combined" else [scope]
    categories = list(RELATION_COLORS)[:2] if is_subject else list(RELATION_COLORS)
    positions = {record: index for index, record in enumerate(records)}
    buckets = {
        (kind, category): {"x": [], "y": [], "customdata": []}
        for kind in types
        for category in categories
        if kind == "exact" or category in {"across_datasets", "across_subjects"}
    }
    for a, b, kind, category in links:
        if positions[a] > positions[b]:
            a, b = b, a
        bucket = buckets[(kind, category)]
        bucket["x"].append(positions[a])
        bucket["y"].append(positions[b])
        display_a, display_b = (a, b) if is_subject else (a[:4], b[:4])
        values = [TYPE_LABELS[kind], RELATION_LABELS[category], *display_a, *display_b]
        bucket["customdata"].append([escape(str(value)) for value in values])

    if is_subject:
        hover = (
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
            "A: Dataset = %{customdata[2]}, Subject ID = %{customdata[3]}<br>"
            "B: Dataset = %{customdata[4]}, Subject ID = %{customdata[5]}<extra></extra>"
        )
    else:
        hover = (
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
            "A: Dataset = %{customdata[2]}, Subject ID = %{customdata[3]}, "
            "Session ID = %{customdata[4]}<br>A: %{customdata[5]}<br>"
            "B: Dataset = %{customdata[6]}, Subject ID = %{customdata[7]}, "
            "Session ID = %{customdata[8]}<br>B: %{customdata[9]}<extra></extra>"
        )
    fig = go.Figure()
    for (kind, category), bucket in buckets.items():
        fig.add_trace(
            go.Scattergl(
                **bucket,
                mode="markers",
                visible=True,
                name=f"{TYPE_LABELS[kind]} - {RELATION_LABELS[category]}",
                marker={"color": RELATION_COLORS[category], "size": marker_size_px},
                opacity=opacity,
                hovertemplate=hover,
                showlegend=False,
                meta={"duplication_type": kind, "relation_category": category},
            )
        )
    columns = SUBJECT_COLUMNS if is_subject else SCAN_COLUMNS
    n = len(records)
    axis_max = max(n - 0.5, 0.5)
    fig.update_xaxes(
        range=[-0.5, axis_max],
        showgrid=False,
        zeroline=False,
        showticklabels=False,
    )
    fig.update_yaxes(
        range=[axis_max, -0.5],
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        scaleanchor="x",
        scaleratio=1,
    )
    _add_dataset_rulers(fig, records)
    fig.add_shape(
        type="rect",
        x0=-0.5,
        x1=axis_max,
        y0=-0.5,
        y1=axis_max,
        line={"color": "#bbbbbb", "width": 1},
        layer="below",
    )
    if not records:
        fig.add_annotation(
            text="No duplication links available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    label = "subject" if is_subject else "scan"
    fig.update_layout(
        title=f"{scope.capitalize()} duplication map - modality={escape(str(modality))} "
        f"({label} x {label}; lower triangle)",
        autosize=True,
        margin={"l": 120, "r": 20, "t": 140, "b": 20},
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        dragmode="pan",
        uirevision=True,
        meta={
            "matrix_scope": scope,
            "axis_level": label,
            "duplication_types": types,
            "relation_categories": categories,
            "axis_records": [dict(zip(columns, record)) for record in records],
        },
    )
    return fig


def build_scan_matrix(
    scans: pd.DataFrame,
    scan_pairs: pd.DataFrame,
    modality: str = "T1w",
    *,
    scope: str = "combined",
    marker_size_px: int = 5,
    opacity: float = 1.0,
) -> go.Figure:
    """Build a scan matrix, preferring exact when a pair has duplicate evidence.

    Axes contain pair participants, including exact copies removed before retrieval.
    The full metadata tuple identifies a scan; file paths alone need not be unique.
    """
    if scope not in {"exact", "combined"}:
        raise ValueError("Scan matrix scope must be 'exact' or 'combined'")
    pair_columns = tuple(
        f"{column}_{side}" for side in ("a", "b") for column in SCAN_COLUMNS
    )
    cleaned = _clean_frame(scan_pairs, (*pair_columns, "relation"))
    if scope == "exact":
        cleaned = cleaned[cleaned["relation"] == "exact"]
    valid_scans = set(
        _clean_frame(scans, SCAN_COLUMNS).itertuples(index=False, name=None)
    )
    unique: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = {}
    for row in cleaned.itertuples(index=False, name=None):
        a, b, kind = tuple(row[:5]), tuple(row[5:10]), row[10]
        if kind not in TYPE_LABELS:
            raise ValueError(f"Unknown duplication type: {kind!r}")
        if a not in valid_scans or b not in valid_scans:
            raise ValueError(
                "A matrix pair endpoint is absent from the original scan manifest"
            )
        if a == b:
            continue
        if kind == "near" and a[:2] == b[:2]:
            raise ValueError("Near duplication must connect different subject records")
        pair = tuple(sorted((a, b)))
        if pair not in unique or kind == "exact":
            unique[pair] = kind
    links = [(a, b, kind, _relationship(a, b)) for (a, b), kind in unique.items()]
    records = _sorted_records({record for a, b, _, _ in links for record in (a, b)})
    return _build_figure(records, links, modality, scope, marker_size_px, opacity)


def build_subject_matrix(
    near_subject_pairs: pd.DataFrame,
    modality: str = "T1w",
    *,
    marker_size_px: int = 5,
    opacity: float = 1.0,
) -> go.Figure:
    """Build the near-only subject map, without projecting pure exact links."""
    columns = tuple(
        f"{column}_{side}" for side in ("a", "b") for column in SUBJECT_COLUMNS
    )
    frame = _clean_frame(near_subject_pairs, columns)
    unique: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    for row in frame.itertuples(index=False, name=None):
        a, b = tuple(row[:2]), tuple(row[2:])
        if a != b:
            unique.add(tuple(sorted((a, b))))
    links = [(a, b, "near", _relationship(a, b)) for a, b in sorted(unique)]
    records = _sorted_records({record for a, b, _, _ in links for record in (a, b)})
    return _build_figure(records, links, modality, "near", marker_size_px, opacity)


FILTER_FUNCTION = """
function happenMatrixVisibility(metadata, enabledTypes, enabledRelations) {
    return metadata.map(function(meta) {
        return enabledTypes.has(meta.duplication_type) &&
               enabledRelations.has(meta.relation_category);
    });
}
"""

FILTER_SCRIPT = (
    FILTER_FUNCTION
    + """
(function() {
    var graph = document.getElementById('{plot_id}');
    var settings = graph.layout.meta;
    var typeLabels = {exact: 'Exact duplication', near: 'Near duplication'};
    var relationLabels = {
        across_datasets: 'Across datasets', across_subjects: 'Across subjects',
        across_sessions: 'Across sessions', within_session: 'Within session'
    };
    var relationColors = {
        across_datasets: '#d62728', across_subjects: '#ffdd00',
        across_sessions: '#2ca02c', within_session: '#000000'
    };
    var enabledTypes = new Set(settings.duplication_types);
    var enabledRelations = new Set(settings.relation_categories);
    var toolbar = document.createElement('div');
    toolbar.className = 'happen-matrix-filters';
    toolbar.setAttribute('aria-label', 'Duplication matrix filters');
    var buttons = [];
    function addButton(key, label, group, selected, color) {
        var button = document.createElement('button');
        button.type = 'button';
        button.textContent = label;
        button.setAttribute('data-filter-group', group);
        button.setAttribute('data-filter-key', key);
        button.style.borderColor = color;
        function updateStyle() {
            var active = selected.has(key);
            button.setAttribute('aria-pressed', String(active));
            button.style.backgroundColor = active ? color : '#ffffff';
            button.style.color = active && ['#000000', '#d62728', '#2ca02c'].includes(color)
                ? '#ffffff' : '#172b43';
            button.style.opacity = active ? '1' : '0.55';
        }
        button.addEventListener('click', function() {
            if (selected.has(key)) selected.delete(key); else selected.add(key);
            updateStyle();
            var visible = happenMatrixVisibility(
                graph.data.map(function(trace) { return trace.meta; }),
                enabledTypes, enabledRelations
            );
            Plotly.restyle(graph, {visible: visible});
        });
        updateStyle();
        buttons.push(button);
        toolbar.appendChild(button);
    }
    if (settings.matrix_scope === 'combined') {
        settings.duplication_types.forEach(function(key) {
            addButton(key, typeLabels[key], 'type', enabledTypes, '#dce6f0');
        });
    }
    settings.relation_categories.forEach(function(key) {
        addButton(key, relationLabels[key], 'relationship', enabledRelations, relationColors[key]);
    });
    graph.parentNode.insertBefore(toolbar, graph);
})();
"""
)


def write_matrix_html(figure: go.Figure, out_html: str | Path) -> Path:
    """Write a self-contained matrix with independent, composable filter buttons."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    html = pio.to_html(
        figure,
        include_plotlyjs=True,
        full_html=True,
        div_id="happen-duplicate-matrix",
        default_height="85vh",
        post_script=FILTER_SCRIPT,
        config={"scrollZoom": True, "displaylogo": False, "responsive": True},
    )
    style = """<style>
    body { margin: 0; font-family: Arial, sans-serif; }
    .happen-matrix-filters { display: flex; flex-wrap: wrap; gap: 8px; padding: 14px 18px 0; }
    .happen-matrix-filters button { border: 2px solid; border-radius: 5px; padding: 7px 12px;
        font: inherit; cursor: pointer; }
    .happen-matrix-filters button:focus-visible { outline: 3px solid #245ca0; outline-offset: 2px; }
    #happen-duplicate-matrix { min-height: 720px; }
    </style>"""
    out_html.write_text(html.replace("</head>", style + "</head>", 1), encoding="utf-8")
    return out_html
