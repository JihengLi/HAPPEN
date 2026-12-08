"""
Author: Jiheng Li
Email: jiheng.li.1@vanderbilt.edu
"""

from __future__ import annotations

import argparse
import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

from .reporting.finalize import finalize_identity_reports
from .review_app import loader
from .review_app.app import create_app
from .review_app.store import DecisionStore


@dataclass
class ReviewConfig:
    config_path: Path
    out_dir: Path
    modality: str
    review_mode: str
    png_root: Path
    candidates_csv: Path
    decisions_csv: Path
    autosave_every: int
    host: str
    port: int
    preview_max_width: int
    debug: bool


def _read_toml(config_path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")

    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"invalid TOML config: {config_path}")

    return cfg


def _require_table(cfg: Dict[str, Any], name: str) -> Dict[str, Any]:
    if name not in cfg:
        raise ValueError(f"config missing required table: [{name}]")
    table = cfg[name]
    if not isinstance(table, dict):
        raise ValueError(f"config table [{name}] must be a table/object")
    return table


def _build_review_config(config_path: Union[str, Path]) -> ReviewConfig:
    config_path = Path(config_path).expanduser().resolve()
    cfg = _read_toml(config_path)

    run_cfg = _require_table(cfg, "run")
    near_cfg = _require_table(cfg, "near")
    review_cfg = _require_table(cfg, "review")

    out = run_cfg.get("out", None)
    if out is None or not str(out).strip():
        raise ValueError("[run].out is required")

    out_dir = Path(str(out)).expanduser().resolve()
    modality = str(run_cfg.get("modality", "T1w")).strip()

    review_mode = str(near_cfg.get("review_mode", "off")).strip().lower()
    if review_mode not in {"off", "lazy", "precompute"}:
        raise ValueError("[near].review_mode must be one of: off, lazy, precompute")

    review_root = out_dir / "near" / "review"
    png_root = review_root / "assets" / "png"
    candidates_csv = review_root / "review_candidates.csv"
    decisions_csv = review_root / "review_decisions.csv"

    autosave_every = max(1, int(review_cfg.get("autosave_every", 1)))
    host = str(review_cfg.get("host", "0.0.0.0")).strip() or "0.0.0.0"
    port = int(review_cfg.get("port", 8000))
    preview_max_width = int(review_cfg.get("preview_max_width", 1200))
    debug = bool(review_cfg.get("debug", False))

    return ReviewConfig(
        config_path=config_path,
        out_dir=out_dir,
        modality=modality,
        review_mode=review_mode,
        png_root=png_root,
        candidates_csv=candidates_csv,
        decisions_csv=decisions_csv,
        autosave_every=autosave_every,
        host=host,
        port=port,
        preview_max_width=preview_max_width,
        debug=debug,
    )


def run_review_app(cfg: ReviewConfig) -> int:
    if cfg.review_mode == "off":
        logging.error(
            "[REVIEW] review_mode=off. Review assets were not enabled in the pipeline config."
        )
        return 2

    if not cfg.png_root.exists():
        logging.error("[REVIEW] png_root does not exist: %s", cfg.png_root)
        return 2

    if not cfg.candidates_csv.exists():
        logging.error(
            "[REVIEW] candidates_csv does not exist: %s",
            cfg.candidates_csv,
        )
        return 2

    cfg.decisions_csv.parent.mkdir(parents=True, exist_ok=True)

    logging.info("[REVIEW] config -> %s", cfg.config_path)
    logging.info("[REVIEW] review_mode -> %s", cfg.review_mode)
    logging.info("[REVIEW] png_root -> %s", cfg.png_root)
    logging.info("[REVIEW] candidates_csv -> %s", cfg.candidates_csv)
    logging.info("[REVIEW] decisions_csv -> %s", cfg.decisions_csv)

    logging.info("[REVIEW] Loading candidates CSV: %s", cfg.candidates_csv)
    df = loader.load_in_csv(cfg.candidates_csv)
    slots = loader.detect_candidate_slots(df)
    queries = loader.parse_queries(df, slots=slots)

    if not queries:
        logging.error("[REVIEW] No queries parsed (check CSV headers/content).")
        return 3

    queries = loader.dedup_undirected_pairs(queries)
    index = loader.build_index(queries)
    logging.info("[REVIEW] Parsed datasets=%d", len(index))

    store = DecisionStore(
        out_csv=cfg.decisions_csv,
        autosave_every=cfg.autosave_every,
    )
    store.init()

    loaded = store.num_decisions() if hasattr(store, "num_decisions") else 0
    logging.info("[REVIEW] Loaded existing decisions=%d", loaded)

    valid_item_keys = loader.collect_valid_item_keys(queries)
    pruned = store.prune_to_existing_items(valid_item_keys)

    logging.info(
        "[REVIEW] Loaded existing decisions=%d, pruned=%d, remaining=%d",
        loaded,
        pruned,
        store.num_decisions(),
    )
    store.export()

    app = create_app(
        index=index,
        png_root=cfg.png_root,
        decision_store=store,
        review_mode=cfg.review_mode,
        preview_max_width=cfg.preview_max_width,
    )

    logging.info("[REVIEW] Starting server: http://%s:%d", cfg.host, cfg.port)
    try:
        app.run(
            host=cfg.host,
            port=cfg.port,
            debug=cfg.debug,
            use_reloader=False,
            threaded=True,
        )
    except KeyboardInterrupt:
        logging.info("[REVIEW] Interrupted. Exporting decisions before exit.")
        try:
            store.export()
        except Exception as e:
            logging.warning("[REVIEW] Failed to export decisions on exit: %s", e)

    return 0


def run_review_finalize(cfg: ReviewConfig) -> int:
    logging.info("[REVIEW] finalize mode")
    logging.info("[REVIEW] near_dir -> %s", cfg.out_dir / "near")
    logging.info("[REVIEW] decisions_csv -> %s", cfg.decisions_csv)

    if not cfg.decisions_csv.exists():
        logging.error(
            "[REVIEW] review_decisions.csv does not exist: %s",
            cfg.decisions_csv,
        )
        return 2

    try:
        finalize_identity_reports(
            out_dir=cfg.out_dir,
            modality=cfg.modality,
        )
    except Exception:
        logging.exception("[REVIEW] finalize failed.")
        return 1

    logging.info("[REVIEW] finalize done.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run review app or finalize reviewed outputs."
    )
    ap.add_argument(
        "config",
        type=Path,
        help="Path to review config TOML file",
    )
    ap.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=["serve", "finalize"],
        help="serve: launch review app; finalize: generate confirmed reports from review_decisions.csv",
    )
    args = ap.parse_args()

    try:
        cfg = _build_review_config(args.config)
    except Exception as e:
        print(f"[REVIEW][ERROR] {e}")
        return 2

    logging.basicConfig(
        level=logging.DEBUG if cfg.debug else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        if args.command == "finalize":
            return run_review_finalize(cfg)
        return run_review_app(cfg)
    except Exception:
        logging.exception("[REVIEW] Unhandled exception.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
