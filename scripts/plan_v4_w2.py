"""PLAN v4 W2 artifacts: E1–E4 manifests, L0 table sample, feature cache.

Usage:
  .venv/Scripts/python.exe scripts/plan_v4_w2.py              # manifests + cache
  .venv/Scripts/python.exe scripts/plan_v4_w2.py --skip-cache # manifests only
  .venv/Scripts/python.exe scripts/plan_v4_w2.py --only-l0    # rewrite L0 sample + its index entry only
Manifests are small and committed. The feature cache (.npy) is git-ignored and
regenerated on each machine; its name carries the dataset hash and a hash of
the feature code so caches from different machines can be compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from plan_v4_data import (  # noqa: E402
    TABLE_KEY, load_delay_rows, provenance, verify_parquet, write_json,
)
from conflict_report import _conflict_mask, _row_hash  # noqa: E402
from plan_v4_features import build_v4_feature_frame, column_groups  # noqa: E402
from plan_v4_splits import (  # noqa: E402
    assert_group_disjoint, assert_validation_disjoint, e1_manifests, e2_manifests,
    SEEDS, e3_manifests, e4_manifests, l0_table_sample, resolve_labels, resolve_split,
    table_codes, validation_table_mask,
)

FEATURE_CODE = ["src/features.py", "src/arc_features.py", "src/plan_v4_features.py",
                "src/plan_v4_data.py"]


def code_hash(files: list[str]) -> str:
    digest = hashlib.sha256()
    for name in files:
        # Normalise line endings so Windows (CRLF checkout) and Linux hash the same.
        digest.update((REPO / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def feature_conflicts(features: pd.DataFrame, target: pd.Series) -> dict:
    """Rows whose feature vector also occurs with a different delay (M0-01).

    The gate is on every cached column (same input set as the W1 check: base
    features + when + related_pin). The count without the pin cap group is
    reported for the "no pin cap" ablation but does not fail the run.
    """
    no_cap = features.drop(columns=column_groups(list(features.columns))["pin_cap"])
    return {
        "rows_all_columns": int(_conflict_mask(_row_hash(features), target).sum()),
        "rows_without_pin_cap": int(_conflict_mask(_row_hash(no_cap), target).sum()),
    }


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_l0_sample(rows: pd.DataFrame, out_dir: Path) -> dict:
    """Write L0_table_sample.csv and return its manifest_index entry."""
    tables = rows.drop_duplicates(TABLE_KEY)[TABLE_KEY + ["family", "topology_type"]]
    l0 = l0_table_sample(tables)
    path = out_dir / "L0_table_sample.csv"
    l0.to_csv(path, index=False, lineterminator="\n")
    entry = {"path": "L0_table_sample.csv", "sha256": file_hash(path), "tables": int(len(l0)),
             "by_family": l0.groupby("family").size().to_dict(),
             "types": int(l0.groupby(["family", "topology_type"]).ngroups),
             "by_vt": l0.groupby("vt_class").size().to_dict(),
             "by_corner": l0.groupby("corner").size().to_dict(),
             "by_table_type": l0.groupby("table_type").size().to_dict()}
    print(f"[L0] {entry['tables']} tables {entry['by_family']} corners {entry['by_corner']}")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=REPO / "data/processed/asap7_nldm.parquet")
    parser.add_argument("--reference", type=Path, default=REPO / "data/asap7_nldm.reference.json",
                        help="committed dataset reference (file + content hash)")
    parser.add_argument("--catalog", type=Path,
                        default=REPO / "experiments/plan_v4/w1/cell_type_catalog.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO / "experiments/plan_v4/manifests")
    parser.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--only-l0", action="store_true",
                        help="only rewrite L0_table_sample.csv and its manifest_index.json entry")
    args = parser.parse_args()
    start = time.time()
    metadata = verify_parquet(args.parquet, args.reference)
    sha = metadata["parquet_sha256"]
    prov = provenance(args.parquet, metadata, REPO)
    catalog = pd.read_csv(args.catalog)

    rows = load_delay_rows(args.parquet)
    rows = rows.merge(catalog[["cell_base", "topology_type", "size"]], on="cell_base",
                      how="left", validate="many_to_one")
    rows = rows.sort_values(TABLE_KEY + ["slew", "load"], kind="mergesort").reset_index(drop=True)
    print(f"[load] {len(rows):,} rows, {time.time() - start:.0f}s")
    if args.only_l0:
        index_path = args.out_dir / "manifest_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["L0_table_sample"] = write_l0_sample(rows, args.out_dir)
        write_json(index_path, index)
        return

    manifests = (e1_manifests(sha) + e2_manifests(sha) + e3_manifests(catalog, sha)
                 + e4_manifests(sha))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index, checks = [], []
    # Computed once: table codes and per-seed table validation masks (else ~2 h for E3).
    codes = table_codes(rows)
    table_val = {seed: validation_table_mask(rows, seed) for seed in SEEDS}
    for manifest in manifests:
        labels = resolve_labels(rows, manifest)
        assert_group_disjoint(rows, labels, manifest)
        n_test = int((labels == "test").sum())
        if n_test == 0 or n_test == len(rows):
            raise AssertionError(f"degenerate split: {manifest}")
        validation_rows = {}
        for seed in manifest.get("train_seeds", [manifest.get("split_seed")]):
            split = resolve_split(rows, manifest, seed, table_val_mask=table_val[seed])
            assert_validation_disjoint(rows, split, manifest, codes=codes)
            validation_rows[str(seed)] = int((split == "validation").sum())
        tag = {"E1": lambda m: f"seed{m['split_seed']}_r{int(m['point_test_ratio'] * 100)}",
               "E2": lambda m: m["heldout_vt"],
               "E3": lambda m: m["heldout_cell_base"].replace("_ASAP7_75t", ""),
               "E4": lambda m: m["heldout_corner"]}[manifest["experiment"]](manifest)
        name = f"{manifest['experiment']}_{tag}.json"
        manifest = {**manifest, "test_rows": n_test, "train_rows": len(rows) - n_test,
                    "validation_rows_by_seed": validation_rows}
        write_json(args.out_dir / name, manifest)
        index.append({"path": name, "sha256": file_hash(args.out_dir / name)})
        checks.append({"manifest": name, "test_rows": n_test})
    print(f"[manifests] {len(index)} written, test and validation group-disjoint, "
          f"{time.time() - start:.0f}s")

    write_json(args.out_dir / "manifest_index.json", {
        "schema_version": 1, "provenance": prov, "count": len(index), "manifests": index,
        "L0_table_sample": write_l0_sample(rows, args.out_dir),
        "by_experiment": pd.Series([m["experiment"] for m in manifests]).value_counts()
        .sort_index().to_dict(),
    })
    if args.skip_cache:
        return

    features = build_v4_feature_frame(rows)
    print(f"[features] {features.shape}, {time.time() - start:.0f}s")
    conflicts = feature_conflicts(features, rows["value"])
    print(f"[conflicts] {conflicts}, {time.time() - start:.0f}s")
    ch = code_hash(FEATURE_CODE)
    stem = f"features_{sha[:12]}_{ch[:12]}"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    matrix = np.ascontiguousarray(features.to_numpy(dtype=np.float32))
    np.save(args.cache_dir / f"{stem}.npy", matrix)
    np.save(args.cache_dir / f"{stem}_target.npy", rows["value"].to_numpy(dtype=np.float32))
    rows[TABLE_KEY + ["slew", "load", "family", "topology_type", "size"]].to_parquet(
        args.cache_dir / f"{stem}_index.parquet", index=False)
    write_json(args.cache_dir / f"{stem}.json", {
        "provenance": prov, "feature_code_sha256": ch, "rows": int(len(rows)),
        "columns": list(features.columns), "groups": column_groups(list(features.columns)),
        "row_order": TABLE_KEY + ["slew", "load"],
        "matrix_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
        "conflicts": conflicts,
    })
    print(f"[cache] {stem} {matrix.shape}, {time.time() - start:.0f}s")
    # Checked after the cache is written so a failure still leaves the artifacts to inspect.
    if conflicts["rows_all_columns"]:
        raise SystemExit(f"M0-01 FAIL: feature conflicts remain: {conflicts}")
    print("M0-01 PASS: zero feature conflicts on the full mainline "
          f"(without pin cap: {conflicts['rows_without_pin_cap']:,} rows, informational)")


if __name__ == "__main__":
    main()
