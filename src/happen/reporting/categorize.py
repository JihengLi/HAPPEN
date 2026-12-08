"""Preserve the existing near-report tables using reconciled pair endpoints."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import pandas as pd

PAIR_COLUMNS = [
    "group_id",
    "dataset_a",
    "subject_id_a",
    "subject_key_a",
    "dataset_b",
    "subject_id_b",
    "subject_key_b",
]
GROUP_COLUMNS = ["group_id", "dataset", "subject_id", "subject_key"]
LEGACY_DATASET_COLUMNS = ["group_id", "dataset", "subject_id"]


def _strings(frame: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")
    result = frame[columns].copy()
    for column in columns:
        result[column] = result[column].fillna("").astype(str).str.strip()
    if not result.empty and result.eq("").any().any():
        raise ValueError(f"{label} contains empty group or subject identifiers")
    return result


def _validated_pairs(pairs: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    pairs = _strings(pairs, PAIR_COLUMNS, "near_subject_pairs")
    groups = _strings(groups, GROUP_COLUMNS, "near_groups").drop_duplicates()
    if groups["subject_key"].duplicated().any():
        raise ValueError(
            "near_groups assigns a subject key to multiple groups or identities"
        )
    if groups.duplicated(["dataset", "subject_id"]).any():
        raise ValueError(
            "near_groups assigns multiple keys to the same subject identity"
        )

    metadata = {
        row.subject_key: (row.group_id, row.dataset, row.subject_id)
        for row in groups.itertuples(index=False)
    }
    rows = []
    for row in pairs.itertuples(index=False):
        if row.subject_key_a == row.subject_key_b:
            raise ValueError("near_subject_pairs contains a self pair")
        for suffix in ("a", "b"):
            subject_key = getattr(row, f"subject_key_{suffix}")
            expected = (
                row.group_id,
                getattr(row, f"dataset_{suffix}"),
                getattr(row, f"subject_id_{suffix}"),
            )
            if metadata.get(subject_key) != expected:
                raise ValueError(
                    f"near_subject_pairs identity/group does not match near_groups: "
                    f"{subject_key!r}"
                )
        a = (row.dataset_a, row.subject_id_a, row.subject_key_a)
        b = (row.dataset_b, row.subject_id_b, row.subject_key_b)
        if a > b:
            a, b = b, a
        rows.append((row.group_id, *a, *b))

    result = pd.DataFrame(rows, columns=PAIR_COLUMNS).drop_duplicates()
    return result.sort_values(PAIR_COLUMNS, kind="mergesort").reset_index(drop=True)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _dataset_filename(dataset: str) -> str:
    return f"{quote(dataset, safe=' _-.')}.csv"


def _is_generated_dataset_report(path: Path) -> bool:
    """Recognize old and current generated files without deleting unrelated CSVs."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        frame = pd.read_csv(path, dtype=str).fillna("")
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
        return False
    if frame.empty:
        return False
    if list(frame.columns) == LEGACY_DATASET_COLUMNS:
        datasets = set(frame["dataset"])
        if len(datasets) != 1:
            return False
        dataset = next(iter(datasets))
        return path.name in {f"{dataset}.csv", _dataset_filename(dataset)}
    if list(frame.columns) == PAIR_COLUMNS:
        datasets = set(frame["dataset_a"]) | set(frame["dataset_b"])
        return len(datasets) == 1 and path.name == _dataset_filename(
            next(iter(datasets))
        )
    return False


def _members(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = [
        (
            row.group_id,
            getattr(row, f"dataset_{side}"),
            getattr(row, f"subject_id_{side}"),
            getattr(row, f"subject_key_{side}"),
        )
        for row in pairs.itertuples(index=False)
        for side in ("a", "b")
    ]
    return (
        pd.DataFrame(rows, columns=GROUP_COLUMNS)
        .drop_duplicates()
        .sort_values(GROUP_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )


def _subject_stats(members: pd.DataFrame) -> pd.DataFrame:
    subjects = members[["dataset", "subject_key"]].drop_duplicates()
    result = subjects.groupby("dataset").size().reset_index(name="n_subjects")
    return result.sort_values(
        ["n_subjects", "dataset"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)


def _cross_dataset_stats(members: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, group in members.groupby("group_id", sort=True):
        set_key = "|".join(sorted(set(group["dataset"])))
        rows.extend((set_key, key) for key in group["subject_key"])
    subjects = pd.DataFrame(rows, columns=["set_key", "subject_key"]).drop_duplicates()
    result = subjects.groupby("set_key").size().reset_index(name="n_subjects")
    return result.sort_values(
        ["n_subjects", "set_key"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)


def write_near_reports(
    near_subject_pairs: pd.DataFrame,
    near_groups: pd.DataFrame,
    near_dir: Path,
) -> None:
    """Keep the original wide group tables and three-column dataset reports.

    Category membership comes from actual near-pair endpoints. In particular,
    two same-dataset subjects linked only by exact evidence do not create a
    within-dataset near report merely because both match a third subject.
    """
    pairs = _validated_pairs(near_subject_pairs, near_groups)
    near_dir = Path(near_dir)
    by_dataset = near_dir / "by_dataset"
    by_category = near_dir / "by_category"
    by_stats = near_dir / "by_category_stats"
    within = pairs[pairs["dataset_a"] == pairs["dataset_b"]].copy()
    across = pairs[pairs["dataset_a"] != pairs["dataset_b"]].copy()

    within_members, across_members = _members(within), _members(across)
    within_rows = []
    max_within = 0
    for (_, dataset), group in within_members.groupby(
        ["group_id", "dataset"], sort=True
    ):
        subjects = group["subject_id"].tolist()
        max_within = max(max_within, len(subjects))
        within_rows.append(
            {
                "dataset": dataset,
                **{f"subject_id_{i}": subject for i, subject in enumerate(subjects, 1)},
            }
        )
    within_columns = ["dataset", *[f"subject_id_{i}" for i in range(1, max_within + 1)]]
    within_table = pd.DataFrame(within_rows, columns=within_columns).fillna("")
    if not within_table.empty:
        within_table = within_table.sort_values(
            ["dataset", "subject_id_1"], kind="mergesort"
        )
    _write_csv(within_table, by_category / "within_datasets.csv")

    across_rows = []
    max_across = 1
    for _, group in across_members.groupby("group_id", sort=True):
        max_across = max(max_across, len(group))
        across_rows.append(
            {
                column: value
                for i, row in enumerate(group.itertuples(index=False), 1)
                for column, value in (
                    (f"dataset_{i}", row.dataset),
                    (f"subject_id_{i}", row.subject_id),
                )
            }
        )
    across_columns = [
        column
        for i in range(1, max_across + 1)
        for column in (f"dataset_{i}", f"subject_id_{i}")
    ]
    across_table = pd.DataFrame(across_rows, columns=across_columns).fillna("")
    if not across_table.empty:
        across_table = across_table.sort_values(
            ["dataset_1", "subject_id_1"], kind="mergesort"
        )
    _write_csv(across_table, by_category / "across_datasets.csv")
    _write_csv(_subject_stats(within_members), by_stats / "within_datasets.csv")
    _write_csv(_cross_dataset_stats(across_members), by_stats / "across_datasets.csv")

    by_dataset.mkdir(parents=True, exist_ok=True)
    current_files = {
        _dataset_filename(dataset): rows
        for dataset, rows in within_members.groupby("dataset", sort=True)
    }
    for path in by_dataset.glob("*.csv"):
        if path.name not in current_files and _is_generated_dataset_report(path):
            path.unlink()
    for filename, rows in current_files.items():
        _write_csv(
            rows[LEGACY_DATASET_COLUMNS].reset_index(drop=True), by_dataset / filename
        )
