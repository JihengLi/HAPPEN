"""Reconcile original records using exact evidence and reviewed near links.

No image files are opened here. A voxel hash identifies image content, whereas
the full original metadata identifies a scan instance. Several original aliases
can resolve to one file. Keeping those instances restores removed records.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pandas as pd

Subject = tuple[str, str]
ScanKey = tuple[str, ...]
META = ("dataset", "subject_id", "session_id", "candidate", "resolved_path")
SIDE = (*META, "subject_key", "can_hash")
GROUP_COLUMNS = (
    "group_id",
    "group_size",
    "dataset",
    "subject_id",
    "subject_key",
    "status",
)
PAIR_COLUMNS = (
    "group_id",
    *(f"{field}_{side}" for side in ("a", "b") for field in SIDE),
    "relation",
    "relation_category",
    "evidence",
)
SUBJECT_PAIR_COLUMNS = (
    "group_id",
    "dataset_a",
    "subject_id_a",
    "subject_key_a",
    "dataset_b",
    "subject_id_b",
    "subject_key_b",
    "relation_category",
)
EDGE_COLUMNS = (
    "dataset_a",
    "subject_id_a",
    "subject_key_a",
    "dataset_b",
    "subject_id_b",
    "subject_key_b",
    "n_yes_scan_pairs",
)
CONFLICT_COLUMNS = (
    "group_id",
    "conflict_type",
    "dataset_a",
    "subject_id_a",
    "subject_key_a",
    "dataset_b",
    "subject_id_b",
    "subject_key_b",
    "path_a",
    "path_b",
    "review_statuses",
    "reason",
    "evidence_path",
)


@dataclass(frozen=True)
class ReconciliationResult:
    scans: pd.DataFrame
    excluded_scans: pd.DataFrame
    final_groups: pd.DataFrame
    scan_pairs: pd.DataFrame
    near_subject_pairs: pd.DataFrame
    reviewed_subject_edges: pd.DataFrame
    conflicts: pd.DataFrame


def _table(path: str | Path | None, required: tuple[str, ...]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=required)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    return frame


def subject_key(subject: Subject) -> str:
    """An unambiguous serialized record key, including literal separator characters."""
    return json.dumps(subject, ensure_ascii=False, separators=(",", ":"))


def _path(value: str) -> str:
    return value.replace("\\", "/")


def _subject(scan: dict[str, str]) -> Subject:
    return scan["dataset"], scan["subject_id"]


def _scan_order(scan: dict[str, str]) -> tuple[str, ...]:
    return tuple(scan[field] for field in META)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[Subject, Subject] = {}

    def add(self, item: Subject) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: Subject) -> Subject:
        self.add(item)
        parent = self.parent[item]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while item != parent:
            next_item = self.parent[item]
            self.parent[item] = parent
            item = next_item
        return parent

    def union(self, a: Subject, b: Subject) -> None:
        left, right = sorted((self.find(a), self.find(b)))
        self.parent[right] = left


def _load_scans(
    valid_csv: str | Path, hashes_csv: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = _table(valid_csv, META)
    for field in ("dataset", "subject_id", "candidate", "resolved_path"):
        if valid[field].eq("").any():
            raise ValueError(f"{valid_csv} contains an empty {field}")
    for field in ("candidate", "resolved_path"):
        valid[field] = valid[field].map(_path)
    valid = valid[list(META)].drop_duplicates().copy()
    hashes = _table(hashes_csv, ("resolved_path", "can_hash"))
    hashes["resolved_path"] = hashes["resolved_path"].map(_path)
    hashes = hashes[["resolved_path", "can_hash"]].drop_duplicates()
    if hashes["resolved_path"].duplicated().any():
        raise ValueError("A scan has conflicting voxel hashes")
    hashes = hashes[hashes["can_hash"] != ""]
    combined = valid.merge(hashes, on="resolved_path", how="left", validate="m:1")
    missing_hash = combined["can_hash"].isna()
    excluded = combined.loc[missing_hash, list(META)].copy()
    excluded["exclude_reason"] = "NO_VOXEL_HASH"
    scans = combined.loc[~missing_hash].copy()
    scans["subject_key"] = [
        subject_key((ds, sid)) for ds, sid in zip(scans.dataset, scans.subject_id)
    ]
    scans = scans.sort_values(list(META), kind="stable").reset_index(drop=True)
    excluded = excluded.sort_values(list(META), kind="stable").reset_index(drop=True)
    return scans, excluded


def _validate_exact(
    path: str | Path | None, by_instance: dict[ScanKey, dict[str, str]]
) -> None:
    exact = _table(path, ("group_id", *META))
    if exact.empty:
        return
    for _, group in exact.groupby("group_id", sort=True):
        hashes = set()
        for row in group.to_dict("records"):
            for field in ("candidate", "resolved_path"):
                row[field] = _path(row[field])
            scan = by_instance.get(_scan_order(row))
            if scan is None:
                raise ValueError(
                    "Exact output refers to an unknown, unhashed, or inconsistent original scan instance"
                )
            if row.get("can_hash") and row["can_hash"] != scan["can_hash"]:
                raise ValueError("Exact output disagrees with the saved voxel hash")
            hashes.add(scan["can_hash"])
        if len(hashes) != 1:
            raise ValueError("An exact group contains different voxel hashes")


def _load_reviews(
    path: str | Path | None, scans: list[dict[str, str]]
) -> list[dict[str, Any]]:
    required = (
        "dataset_1",
        "subject_id_1",
        "path_1",
        "dataset_2",
        "subject_id_2",
        "path_2",
        "QA_status",
    )
    frame = _table(path, required)
    aliases: dict[str, list[dict[str, str]]] = defaultdict(list)
    for scan in scans:
        for alias in sorted({scan["candidate"], scan["resolved_path"]}):
            aliases[alias].append(scan)

    def resolve(row: dict[str, str], side: int) -> dict[str, str]:
        record = row[f"dataset_{side}"], row[f"subject_id_{side}"]
        reference = _path(row[f"path_{side}"])
        matches = [
            scan
            for scan in aliases.get(reference, [])
            if _subject(scan) == record
            and (
                not row.get(f"session_id_{side}")
                or scan["session_id"] == row[f"session_id_{side}"]
            )
        ]
        # Prefer an explicitly named candidate alias; a resolved file path can
        # still identify another record when dataset/subject/session disambiguate it.
        candidate_matches = [scan for scan in matches if scan["candidate"] == reference]
        if candidate_matches:
            matches = candidate_matches
        if len(matches) != 1:
            raise ValueError(
                f"Review endpoint is unknown, ambiguous, unhashed, or has inconsistent "
                f"metadata: {record!r}, {row[f'path_{side}']!r}"
            )
        return matches[0]

    # The review app exports one current decision per scan pair. Conflicting
    # duplicate rows from externally combined files are not silently resolved.
    decisions: dict[tuple[ScanKey, ScanKey], dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        status = row["QA_status"].casefold()
        if status not in {"yes", "no", "maybe"}:
            raise ValueError(f"Unknown review decision: {row['QA_status']!r}")
        a, b = sorted((resolve(row, 1), resolve(row, 2)), key=_scan_order)
        if _scan_order(a) == _scan_order(b):
            raise ValueError("A review decision compares a scan with itself")
        key = _scan_order(a), _scan_order(b)
        decision = decisions.setdefault(
            key, {"a": a, "b": b, "statuses": set(), "reasons": set()}
        )
        decision["statuses"].add(status)
        if row.get("reason"):
            decision["reasons"].add(row["reason"])
    return [decisions[key] for key in sorted(decisions)]


def _relation_category(a: dict[str, str], b: dict[str, str]) -> str:
    if a["dataset"] != b["dataset"]:
        return "across_datasets"
    if a["subject_id"] != b["subject_id"]:
        return "across_subjects"
    # Preserve the exact report's convention: an unspecified session does not
    # establish an across-session relationship.
    if not a["session_id"] or not b["session_id"] or a["session_id"] == b["session_id"]:
        return "within_session"
    return "across_sessions"


def _scan_pair(
    a: dict[str, str],
    b: dict[str, str],
    group_id: str,
    relation: str,
    evidence: str,
) -> dict[str, Any]:
    a, b = sorted((a, b), key=_scan_order)
    return {
        "group_id": group_id,
        **{
            f"{field}_{side}": scan[field]
            for side, scan in (("a", a), ("b", b))
            for field in SIDE
        },
        "relation": relation,
        "relation_category": _relation_category(a, b),
        "evidence": evidence,
    }


def _subject_pair(a: Subject, b: Subject, group_id: str) -> dict[str, Any]:
    a, b = sorted((a, b))
    return {
        "group_id": group_id,
        "dataset_a": a[0],
        "subject_id_a": a[1],
        "subject_key_a": subject_key(a),
        "dataset_b": b[0],
        "subject_id_b": b[1],
        "subject_key_b": subject_key(b),
        "relation_category": "across_subjects" if a[0] == b[0] else "across_datasets",
    }


def _evidence_path(
    adjacency: dict[Subject, dict[Subject, str]], start: Subject, end: Subject
) -> str:
    queue = deque([start])
    previous: dict[Subject, Subject | None] = {start: None}
    while queue:
        current = queue.popleft()
        if current == end:
            break
        for neighbor in sorted(adjacency.get(current, {})):
            if neighbor not in previous:
                previous[neighbor] = current
                queue.append(neighbor)
    path = []
    current = end
    while previous[current] is not None:
        parent = previous[current]
        path.append(
            {
                "record_a": parent,
                "record_b": current,
                "relation": adjacency[parent][current],
            }
        )
        current = parent
    return json.dumps(list(reversed(path)), ensure_ascii=False, separators=(",", ":"))


def reconcile_identity_groups(
    valid_csv: str | Path,
    hashes_csv: str | Path,
    exact_duplicates_csv: str | Path | None = None,
    review_decisions_csv: str | Path | None = None,
) -> ReconciliationResult:
    """Build original-record groups and unique original-scan relationships.

    Final groups include single-record exact duplication as ``group_size=1``.
    A group containing an explicit No, or conflicting current review decisions,
    is quarantined: its exact scan facts remain, but no near scan or subject
    associations are emitted. ``Maybe`` alone never creates or rejects a link.
    Non-identical scans inside one original record are not duplicate findings.
    """
    scans, excluded = _load_scans(valid_csv, hashes_csv)
    rows = scans.to_dict("records")
    by_instance = {_scan_order(row): row for row in rows}
    _validate_exact(exact_duplicates_csv, by_instance)
    reviews = _load_reviews(review_decisions_csv, rows)
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_record: dict[Subject, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_hash[row["can_hash"]].append(row)
        by_record[_subject(row)].append(row)

    uf = _UnionFind()
    adjacency: dict[Subject, dict[Subject, str]] = defaultdict(dict)

    def connect(a: Subject, b: Subject, relation: str) -> None:
        uf.union(a, b)
        if a != b:
            old = adjacency[a].get(b)
            label = "exact" if "exact" in (old, relation) else relation
            adjacency[a][b] = label
            adjacency[b][a] = label

    exact_groups = [by_hash[key] for key in sorted(by_hash) if len(by_hash[key]) > 1]
    for group in exact_groups:
        records = sorted({_subject(scan) for scan in group})
        uf.add(records[0])
        for record in records[1:]:
            connect(records[0], record, "exact")

    yes_scans: set[tuple[ScanKey, ScanKey]] = set()
    edge_counts: dict[tuple[Subject, Subject], int] = defaultdict(int)
    for review in reviews:
        a, b = review["a"], review["b"]
        sa, sb = _subject(a), _subject(b)
        if "yes" in review["statuses"]:
            connect(sa, sb, "reviewed_near")
            yes_scans.add(tuple(sorted((_scan_order(a), _scan_order(b)))))
            if sa != sb:
                edge_counts[tuple(sorted((sa, sb)))] += 1
        elif sa == sb and "no" in review["statuses"]:
            # A No between scans assigned to one record is a possible mixed
            # record, even if that record has no accepted external links.
            uf.add(sa)

    components: dict[Subject, list[Subject]] = defaultdict(list)
    for record in sorted(uf.parent):
        components[uf.find(record)].append(record)
    ordered = sorted(
        (sorted(items) for items in components.values()),
        key=lambda items: (len(items), items),
    )
    group_of = {
        record: f"group_{i:06d}"
        for i, items in enumerate(ordered, 1)
        for record in items
    }

    conflicts = []
    conflicted: set[str] = set()
    for review in reviews:
        a, b = review["a"], review["b"]
        sa, sb = _subject(a), _subject(b)
        gid = group_of.get(sa, "")
        connected = bool(gid and group_of.get(sb) == gid)
        statuses = review["statuses"]
        if not connected or not ("no" in statuses or len(statuses) > 1):
            continue
        conflicted.add(gid)
        conflict_type = (
            "conflicting_review_decisions"
            if len(statuses) > 1
            else "within_record_no"
            if sa == sb
            else "no_inside_identity_group"
        )
        item = _subject_pair(sa, sb, gid)
        item.pop("relation_category")
        conflicts.append(
            {
                **item,
                "conflict_type": conflict_type,
                "path_a": a["resolved_path"],
                "path_b": b["resolved_path"],
                "review_statuses": ";".join(sorted(statuses)),
                "reason": "; ".join(sorted(review["reasons"])),
                "evidence_path": _evidence_path(adjacency, sa, sb),
            }
        )

    groups = []
    for items in ordered:
        gid = group_of[items[0]]
        for ds, sid in items:
            groups.append(
                {
                    "group_id": gid,
                    "group_size": len(items),
                    "dataset": ds,
                    "subject_id": sid,
                    "subject_key": subject_key((ds, sid)),
                    "status": "conflict" if gid in conflicted else "confirmed",
                }
            )

    pairs = []
    for group in exact_groups:
        for a, b in combinations(group, 2):
            pairs.append(
                _scan_pair(a, b, group_of[_subject(a)], "exact", "direct_exact")
            )

    near_subject_pairs = []
    for items in ordered:
        gid = group_of[items[0]]
        if gid in conflicted:
            continue
        for sa, sb in combinations(items, 2):
            has_near = False
            for a, b in product(by_record[sa], by_record[sb]):
                if a["can_hash"] == b["can_hash"]:
                    continue
                has_near = True
                direct = tuple(sorted((_scan_order(a), _scan_order(b)))) in yes_scans
                pairs.append(
                    _scan_pair(
                        a, b, gid, "near", "direct_review" if direct else "inferred"
                    )
                )
            if has_near:
                near_subject_pairs.append(_subject_pair(sa, sb, gid))

    edges = []
    for (sa, sb), count in sorted(edge_counts.items()):
        edge = _subject_pair(sa, sb, "")
        edge.pop("group_id")
        edge.pop("relation_category")
        edge["n_yes_scan_pairs"] = count
        edges.append(edge)

    pair_frame = pd.DataFrame(pairs, columns=PAIR_COLUMNS)
    if not pair_frame.empty:
        pair_frame = pair_frame.sort_values(
            [*(f"{field}_{side}" for side in ("a", "b") for field in META), "relation"],
            kind="stable",
        ).reset_index(drop=True)
    return ReconciliationResult(
        scans=scans,
        excluded_scans=excluded,
        final_groups=pd.DataFrame(groups, columns=GROUP_COLUMNS),
        scan_pairs=pair_frame,
        near_subject_pairs=pd.DataFrame(
            near_subject_pairs, columns=SUBJECT_PAIR_COLUMNS
        ),
        reviewed_subject_edges=pd.DataFrame(edges, columns=EDGE_COLUMNS),
        conflicts=pd.DataFrame(conflicts, columns=CONFLICT_COLUMNS),
    )
