"""Regenerate reviewed identity reports from saved CSVs, without image inference."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .categorize import write_near_reports
from .matrix import build_scan_matrix, build_subject_matrix, write_matrix_html
from .reconcile import ReconciliationResult, reconcile_identity_groups


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _near_groups(result: ReconciliationResult) -> pd.DataFrame:
    """Summarize restored near members using the original group-table schema."""
    columns = ["group_id", "group_size", "dataset", "subject_id", "subject_key"]
    pairs = result.near_subject_pairs
    if pairs.empty:
        return result.final_groups.iloc[:0][columns].copy()
    members = set(zip(pairs.dataset_a, pairs.subject_id_a))
    members.update(zip(pairs.dataset_b, pairs.subject_id_b))
    groups = result.final_groups
    return groups.loc[
        [
            (dataset, subject) in members
            for dataset, subject in zip(groups.dataset, groups.subject_id)
        ],
        columns,
    ].copy()


def finalize_identity_reports(
    out_dir: str | Path, modality: str = "T1w"
) -> ReconciliationResult:
    """Restore exact-stage members, reconcile reviewed links, and write three maps.

    No MRI files, embeddings, or review assets are opened or changed. A conflicted
    component retains its exact scan facts but contributes no inferred near pairs.
    """
    out_dir = Path(out_dir).expanduser()
    exact_dir, near_dir = out_dir / "exact", out_dir / "near"
    combined_dir = out_dir / "combined"
    print("[FINALIZE] Reconcile original exact members and reviewed identity links")
    result = reconcile_identity_groups(
        valid_csv=exact_dir / "valid.csv",
        hashes_csv=exact_dir / f"{modality}_hashes.csv",
        exact_duplicates_csv=exact_dir / "duplicates.csv",
        review_decisions_csv=near_dir / "review" / "review_decisions.csv",
    )
    near_groups = _near_groups(result)
    _write_csv(result.reviewed_subject_edges, near_dir / "subject_edges.csv")
    _write_csv(near_groups, near_dir / "subject_groups.csv")
    _write_csv(result.final_groups, combined_dir / "subject_groups.csv")
    for obsolete in (
        near_dir / "subject_pairs.csv",
        combined_dir / "scan_pairs.csv",
        combined_dir / "excluded_scans.csv",
    ):
        obsolete.unlink(missing_ok=True)
    conflicts_path = combined_dir / "conflicts.csv"
    if result.conflicts.empty:
        conflicts_path.unlink(missing_ok=True)
    else:
        _write_csv(result.conflicts, conflicts_path)
    write_near_reports(result.near_subject_pairs, near_groups, near_dir)

    for scope, directory in (("exact", exact_dir), ("combined", combined_dir)):
        path = directory / "figures" / f"files_matrix_{modality}.html"
        if scope == "exact" and path.exists():
            continue
        figure = build_scan_matrix(
            result.scans, result.scan_pairs, modality, scope=scope
        )
        write_matrix_html(figure, path)
        print(f"[FINALIZE] {scope} scan matrix -> {path}")
    near_figure = build_subject_matrix(result.near_subject_pairs, modality)
    near_path = near_dir / "figures" / f"files_matrix_{modality}.html"
    write_matrix_html(near_figure, near_path)
    print(f"[FINALIZE] near subject matrix -> {near_path}")
    if not result.conflicts.empty:
        print(
            f"[WARN] {len(result.conflicts):,} contradictory No decision(s); "
            "near expansion is withheld for their components. "
            f"See {combined_dir / 'conflicts.csv'}"
        )
    if not result.excluded_scans.empty:
        print(
            f"[WARN] {len(result.excluded_scans):,} scans lack saved voxel hashes; "
            "excluded from reconciliation."
        )
    print(
        f"[FINALIZE] {len(result.scan_pairs):,} scan pairs; "
        f"{len(result.near_subject_pairs):,} near subject pairs"
    )
    return result
