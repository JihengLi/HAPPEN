"""Scan and subject matrices using the original duplication-report layouts."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from .layout import build_file_figure, build_subject_figure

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


def _legacy_buckets(
    records: list[tuple[str, ...]],
    links: list[tuple[tuple[str, ...], tuple[str, ...], str, str]],
    *,
    subject: bool,
    kind: str,
) -> dict:
    categories = (
        ("across_datasets", "within_dataset") if subject else tuple(RELATION_COLORS)
    )
    buckets = {category: {"x": [], "y": [], "custom": []} for category in categories}
    positions = {record: index for index, record in enumerate(records)}
    for a, b, relation, category in links:
        if relation != kind:
            continue
        if positions[a] > positions[b]:
            a, b = b, a
        x, y = positions[a], positions[b]
        key = (
            "within_dataset" if subject and category == "across_subjects" else category
        )
        custom = [x, y, category, *a, *b]
        if not subject:
            custom = [x, y, category, *a[:3], *b[:3], a[3], b[3], a[4], b[4]]
        # Metadata appears as HTML in hover text; keep its original display structure.
        custom = [
            escape(value) if isinstance(value, str) else value for value in custom
        ]
        buckets[key]["x"].append(x)
        buckets[key]["y"].append(y)
        buckets[key]["custom"].append(custom)
    return buckets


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
    columns = SUBJECT_COLUMNS if is_subject else SCAN_COLUMNS
    frame = pd.DataFrame.from_records(records, columns=columns)
    builder = build_subject_figure if is_subject else build_file_figure
    figure = None
    for kind in types:
        buckets = _legacy_buckets(records, links, subject=is_subject, kind=kind)
        if scope == "combined":
            for category, bucket in buckets.items():
                for custom in bucket["custom"]:
                    custom[2] = RELATION_LABELS[category]
        current = builder(frame, modality, buckets, marker_size_px, opacity)
        for trace in current.data:
            trace.meta = {"duplication_type": kind, "relation_category": trace.name}
            if scope == "combined":
                trace.showlegend = False
                trace.hovertemplate = (
                    f"<b>Type: {TYPE_LABELS[kind]}</b><br>"
                    "<b>Category: %{customdata[2]}</b><br>"
                    "<span style='font-family:monospace'>A: Dataset = %{customdata[3]}, Subject ID = %{customdata[4]}, Session ID = %{customdata[5]}<br>"
                    "<span style='font-family:monospace'>B: Dataset = %{customdata[6]}, Subject ID = %{customdata[7]}, Session ID = %{customdata[8]}<br>"
                    "<extra></extra>"
                )
        if figure is None:
            figure = current
        else:
            figure.add_traces(current.data)
    figure.update_layout(
        meta={
            "matrix_scope": scope,
            "axis_level": "subject" if is_subject else "scan",
            "duplication_types": types,
            "relation_categories": categories,
            "axis_records": [dict(zip(columns, record)) for record in records],
        }
    )
    if scope == "combined":
        figure.update_layout(title_text="Duplication matrix (only lower-triangle)")
        for group, labels in (("type", TYPE_LABELS), ("relationship", RELATION_LABELS)):
            for key, label in labels.items():
                figure.add_trace(
                    go.Scattergl(
                        x=[None],
                        y=[None],
                        mode="none" if group == "type" else "markers",
                        name=label,
                        marker={
                            "color": "#000000"
                            if group == "type"
                            else RELATION_COLORS[key],
                            "size": marker_size_px,
                        },
                        opacity=opacity,
                        hoverinfo="skip",
                        showlegend=True,
                        visible=True,
                        meta={"filter_group": group, "filter_key": key},
                    )
                )
    return figure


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
        if (meta.filter_group) {
            var selected = meta.filter_group === 'type' ? enabledTypes : enabledRelations;
            return selected.has(meta.filter_key) ? true : 'legendonly';
        }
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
    var enabledTypes = new Set(settings.duplication_types);
    var enabledRelations = new Set(settings.relation_categories);
    graph.on('plotly_legendclick', function(event) {
        var meta = graph.data[event.curveNumber].meta;
        if (!meta || !meta.filter_group) return false;
        var selected = meta.filter_group === 'type' ? enabledTypes : enabledRelations;
        if (selected.has(meta.filter_key)) selected.delete(meta.filter_key);
        else selected.add(meta.filter_key);
        Plotly.restyle(graph, {visible: happenMatrixVisibility(
            graph.data.map(function(trace) { return trace.meta; }),
            enabledTypes, enabledRelations
        )});
        return false;
    });
    graph.on('plotly_legenddoubleclick', function() { return false; });
})();
"""
)


def write_matrix_html(figure: go.Figure, out_html: str | Path) -> Path:
    """Write the original Plotly HTML format with native legend controls."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    pio.write_html(
        figure,
        out_html,
        include_plotlyjs="cdn",
        auto_open=False,
        post_script=FILTER_SCRIPT
        if figure.layout.meta["matrix_scope"] == "combined"
        else None,
        config={"scrollZoom": True, "displaylogo": False},
    )
    return out_html
