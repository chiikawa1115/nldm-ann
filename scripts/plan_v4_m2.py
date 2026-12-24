"""Plan v4 M2-00: score per-type MLP runs the same way as the M1 baselines.

`python scripts/plan_v4_m2.py aggregate --runs-root DIR --method mlp_l1`
`python scripts/plan_v4_m2.py select --runs-root DIR --out OUT_JSON`

Every per-type training run (`src/plan_v4_train.py`) writes `config.json`, `metrics.json` and
`test_pred.npz` (cache row positions, true and predicted delay in ps). This script finds the runs
below --runs-root, groups them by (manifest, seed), checks that each group is one complete and
consistent set of per-type models, and re-scores the concatenated predictions with exactly the
M1 machinery (same scopes, same `scope_metrics`, same jsonl/npz/per-cell layout), so
`plan_v4_m1.py summary` puts the MLP in the same tables as the baselines.

Nothing here trains or tunes. A group is refused when a type is missing or duplicated, a test
row is uncovered or doubly covered, the manifest file changed since training, the saved true
delays differ from the cache, or an E2 run was not refit on train+validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import plan_v4_m1 as m1  # noqa: E402
import plan_v4_train as trainer  # noqa: E402
from plan_v4_splits import SEEDS, validation_vt  # noqa: E402

TEST_PRED_FILE = "test_pred.npz"
Y_TOL = 1e-3  # ps; the cache target is float32

# Locked M2-10 hyperparameter candidates & selection rules (NEXT_STEPS_2026-12-22.md §3).
M2_10_CANDIDATES: dict[str, dict[str, object]] = {
    "C0": {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-5},
    "C1": {"hidden_dims": [64, 64], "lr": 1e-3, "weight_decay": 1e-5},
    "C2": {"hidden_dims": [256, 256, 128], "lr": 1e-3, "weight_decay": 1e-5},
    "C3": {"hidden_dims": [128, 128, 64], "lr": 3e-4, "weight_decay": 1e-5},
    "C4": {"hidden_dims": [128, 128, 64], "lr": 3e-3, "weight_decay": 1e-5},
    "C5": {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-3},
    "C6": {"hidden_dims": [256, 256, 128], "lr": 3e-4, "weight_decay": 1e-3},
}
M2_10_TYPES = ("INV", "BUF", "NAND2", "XNOR2", "AO21", "AOI22", "OA21", "OAI22")
M2_10_SEEDS = (11, 23)
M2_10_MIN_REL_IMPROVEMENT = 0.02
LOCKED_S3_BUDGET = {"micro_batch": 1024, "epochs": 3000, "patience": 150}
FIXED_S3_SELECT = {
    "target_transform": "zscore",
    "select_best": "val",
    "max_train_rows": None,
    "vt_onehot": False,
    "no_refit": False,
    "no_test": True,
    "min_refit_updates": 0,
}


def _manifest_name(config: dict) -> str:
    return str(config["manifest"]).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".json")


def discover_runs(runs_root: Path) -> dict[tuple[str, int], list[dict]]:
    """(manifest name, seed) -> per-type runs found below runs_root."""
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for config_path in sorted(runs_root.rglob("config.json")):
        run_dir = config_path.parent
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("no_test") or not (run_dir / TEST_PRED_FILE).exists():
            continue  # a validation-only run has nothing to score
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        groups[(_manifest_name(config), int(config["seed"]))].append(
            {"dir": run_dir, "config": config, "metrics": metrics})
    return groups


def assemble_group(name: str, seed: int, runs: list[dict], cache, scopes, manifest: dict
                   ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rows and predictions for one (manifest, seed), or SystemExit naming the problem."""
    tag = f"{name}_s{seed}"
    manifest_path = m1.MANIFEST_DIR / f"{name}.json"
    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    expected_types = m1.train_types(manifest, cache, None)
    seen: dict[str, dict] = {}
    for run in runs:
        cfg = run["config"]
        if len(cfg["types"]) != 1:
            raise SystemExit(f"{tag}: {run['dir']} trained {cfg['types']}; need one type per run")
        topology = cfg["types"][0]
        if topology in seen:
            raise SystemExit(f"{tag}: type {topology} found twice "
                             f"({seen[topology]['dir']} and {run['dir']})")
        if cfg.get("manifest_sha256") != sha:
            raise SystemExit(f"{tag}: {run['dir']} was trained on another version of "
                             f"{name}.json (manifest_sha256 differs)")
        if manifest["experiment"] == "E2" and not cfg.get("refit_train_plus_validation"):
            raise SystemExit(f"{tag}: {run['dir']} is not refit on train+validation (E2)")
        seen[topology] = run
    missing = sorted(set(expected_types) - set(seen))
    extra = sorted(set(seen) - set(expected_types))
    if missing or extra:
        raise SystemExit(f"{tag}: missing types {missing}, unexpected types {extra}")

    test_rows = scopes.test_rows(name, manifest)  # ascending cache positions
    pred = np.full(test_rows.size, np.nan)
    covered = np.zeros(test_rows.size, dtype=np.int8)
    for topology, run in sorted(seen.items()):
        saved = np.load(run["dir"] / TEST_PRED_FILE)
        rows = saved["rows"]
        pos = np.searchsorted(test_rows, rows)
        if pos.size and (pos.max() >= test_rows.size or not np.array_equal(test_rows[pos], rows)):
            raise SystemExit(f"{tag}/{topology}: saved rows are not test rows of {name}")
        if not np.allclose(saved["y_true"], cache.y[rows], atol=Y_TOL, rtol=0):
            raise SystemExit(f"{tag}/{topology}: saved true delays differ from the cache")
        if cache.types[rows].size and not (cache.types[rows] == topology).all():
            raise SystemExit(f"{tag}/{topology}: saved rows contain other topology types")
        pred[pos] = saved["pred_ps"]
        covered[pos] += 1
    if (covered != 1).any():
        raise SystemExit(f"{tag}: {int((covered == 0).sum())} test rows uncovered, "
                         f"{int((covered > 1).sum())} covered twice")

    per_type = {}
    for topology, run in sorted(seen.items()):
        mt, cf = run["metrics"], run["config"]
        per_type[topology] = {
            "best_epoch": mt.get("best_epoch"),
            "stage1_hit_epoch_cap": mt.get("stage1_hit_epoch_cap"),
            "n_params": cf.get("n_params"),
            "refit": bool(cf.get("refit_train_plus_validation")),
            "train_seconds": mt.get("train_seconds"),
        }
    info = {"per_type": per_type, "n_types": len(per_type),
            "types_hit_epoch_cap": sorted(t for t, d in per_type.items() if d["stage1_hit_epoch_cap"]),
            "manifest_sha256": sha,
            "hidden_dims": next(iter(seen.values()))["config"].get("hidden_dims"),
            "note": "scored from saved test_pred.npz by plan_v4_m2.py aggregate (M2-00)"}
    return test_rows, pred, info


def cmd_aggregate(args) -> None:
    cache = m1.Cache(args.cache_dir, args.cache_stem)
    scopes = m1.Scopes(cache)
    manifests = dict(m1.load_manifests(list(args.exp)))
    groups = discover_runs(args.runs_root)
    if not groups:
        raise SystemExit(f"no scored per-type runs found below {args.runs_root}")
    recorders: dict[str, m1.Recorder] = {}
    wanted = {(n, s) for n, mf in manifests.items() for s in m1.run_seeds(mf, list(SEEDS))}
    unknown = sorted(k for k in groups if k[0] not in manifests)
    if unknown:
        print(f"[warn] ignoring runs of manifests outside --exp or the M1 set: {unknown}", flush=True)
    stray = sorted(k for k in groups if k[0] in manifests and k not in wanted)
    if stray:
        raise SystemExit(f"runs with a seed that is not run for that manifest: {stray}")
    done = 0
    for (name, seed) in sorted(k for k in groups if k in wanted):
        manifest = manifests[name]
        exp = manifest["experiment"]
        rec = recorders.setdefault(exp, m1.Recorder(args.out_root, args.method, exp, args.pred_root))
        run_id = f"{name}_s{seed}"
        if run_id in rec.done:
            continue
        rows, pred, info = assemble_group(name, seed, groups[(name, seed)], cache, scopes, manifest)
        rec.record(run_id, name, manifest, seed, rows, pred, scopes.masks(name, manifest), cache,
                   info, required=m1.required_scopes(args.method, exp))
        done += 1
    missing = sorted(wanted - set(groups))
    print(f"[aggregate] scored {done} new (manifest, seed) groups; "
          f"{len(wanted) - len(missing)}/{len(wanted)} groups present in runs-root", flush=True)
    if missing and args.require_complete:
        raise SystemExit(f"missing groups: {missing}")
    if missing:
        print(f"[aggregate] not yet available: {missing[:6]}{' ...' if len(missing) > 6 else ''}",
              flush=True)


def cmd_select(args) -> dict:
    """M2-10 validation-only per-fold hyperparameter selection (NEXT_STEPS_2026-12-22.md §3).

    Reads ONLY `metrics.json["validation"]["macro"]["MAE"]` (and Stage-1 convergence metadata);
    never inspects `metrics.json["test"]`. Refuses incomplete trees, mismatched settings,
    mixed cache stems/manifest hashes, or any run with `test_pred.npz`.
    """
    expected_types = tuple(args.types) if args.types else M2_10_TYPES
    if not expected_types or len(set(expected_types)) != len(expected_types):
        raise SystemExit(f"invalid --types for select: {expected_types}")
    if not args.runs_root.is_dir():
        raise SystemExit(f"missing M2-10 runs root: {args.runs_root}")

    e2_list = m1.load_manifests(["E2"])
    e2_manifests = dict(e2_list)
    manifest_shas = {
        name: hashlib.sha256((m1.MANIFEST_DIR / f"{name}.json").read_bytes()).hexdigest()
        for name in e2_manifests
    }

    allowed_roots = {(args.runs_root / c).resolve() for c in M2_10_CANDIDATES}
    for cfg_path in sorted(args.runs_root.rglob("config.json")):
        resolved = cfg_path.resolve()
        if not any(root in resolved.parents for root in allowed_roots):
            raise SystemExit(f"unexpected config.json outside C0..C6: {cfg_path}")

    runs: dict[tuple[str, str, int, str], dict] = {}
    stems: set[str] = set()
    expected_keys = {
        (fold, seed, topology)
        for fold in e2_manifests
        for seed in M2_10_SEEDS
        for topology in expected_types
    }
    for cand, cand_hp in M2_10_CANDIDATES.items():
        cand_dir = args.runs_root / cand
        if not cand_dir.is_dir():
            raise SystemExit(f"missing candidate directory: {cand_dir}")
        seen_in_cand: set[tuple[str, int, str]] = set()
        for cfg_path in sorted(cand_dir.rglob("config.json")):
            run_dir = cfg_path.parent
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            types = cfg.get("types")
            if not isinstance(types, list) or len(types) != 1 or types[0] not in expected_types:
                raise SystemExit(
                    f"{cand}: {run_dir} has types={types}; expected one of {list(expected_types)}"
                )
            topology = types[0]
            fold = _manifest_name(cfg)
            if fold not in e2_manifests:
                raise SystemExit(f"{cand}: {run_dir} manifest {fold} is not an E2 fold")
            seed = int(cfg["seed"])
            if seed not in M2_10_SEEDS:
                raise SystemExit(
                    f"{cand}: {run_dir} has seed={seed}; expected one of {list(M2_10_SEEDS)}"
                )
            key = (fold, seed, topology)
            if key in seen_in_cand:
                raise SystemExit(f"{cand}: duplicate run for {fold}/s{seed}/{topology} at {run_dir}")
            tf = cfg.get("target_transform")
            tf_kind = tf.get("kind") if isinstance(tf, dict) else tf
            have = {"min_refit_updates": 0, **cfg, "target_transform": tf_kind}
            want = {
                **cand_hp,
                **LOCKED_S3_BUDGET,
                **FIXED_S3_SELECT,
                "manifest_sha256": manifest_shas[fold],
                "experiment": "E2",
            }
            differ = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
            if differ:
                raise SystemExit(f"{cand}: {run_dir} settings differ from locked {cand}: {differ}")
            if (run_dir / TEST_PRED_FILE).exists():
                raise SystemExit(
                    f"{cand}: {run_dir} contains {TEST_PRED_FILE}; M2-10 must use --no-test runs"
                )
            stem = cfg.get("cache_stem")
            if not isinstance(stem, str) or not stem:
                raise SystemExit(f"{cand}: {run_dir} missing cache_stem")
            stems.add(stem)

            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                raise SystemExit(f"{cand}: {run_dir} missing metrics.json")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            val_mae = metrics["validation"]["macro"]["MAE"]
            if (
                isinstance(val_mae, bool)
                or not isinstance(val_mae, (int, float))
                or not np.isfinite(val_mae)
            ):
                raise SystemExit(
                    f"{cand}: {run_dir} non-finite validation macro MAE: {val_mae!r}"
                )
            seen_in_cand.add(key)
            runs[(cand, fold, seed, topology)] = {
                "val_mae": float(val_mae),
                "best_epoch": metrics.get("best_epoch"),
                "epochs_run": metrics.get("epochs_run"),
                "stage1_hit_epoch_cap": bool(metrics.get("stage1_hit_epoch_cap")),
            }

        missing = sorted(expected_keys - seen_in_cand)
        if missing:
            raise SystemExit(
                f"{cand}: missing {len(missing)} runs: {missing[:6]}"
                f"{' ...' if len(missing) > 6 else ''}"
            )

    if len(stems) != 1:
        raise SystemExit(f"inconsistent cache_stem across M2-10 runs: {sorted(stems)}")
    cache_stem = next(iter(stems))
    if args.cache_stem is not None and cache_stem != args.cache_stem:
        raise SystemExit(f"cache_stem {cache_stem} does not match --cache-stem {args.cache_stem}")

    folds_report: dict[str, dict] = {}
    for fold_name, manifest in e2_list:
        val_vt_by_seed = {s: validation_vt(manifest, s) for s in M2_10_SEEDS}
        val_vts = set(val_vt_by_seed.values())
        if len(val_vts) != 2 or (val_vts & {manifest["heldout_vt"], manifest["reference_vt"]}):
            raise SystemExit(
                f"{fold_name}: invalid validation VTs for seeds {M2_10_SEEDS}: {val_vt_by_seed}"
            )
        cand_scores: dict[str, dict] = {}
        fold_capped: list[str] = []
        for cand in M2_10_CANDIDATES:
            by_val_vt: dict[str, float] = {}
            detail_by_val_vt: dict[str, dict] = {}
            cand_capped: list[str] = []
            for s, val_vt in val_vt_by_seed.items():
                per_type = {
                    t: runs[(cand, fold_name, s, t)]["val_mae"] for t in expected_types
                }
                vt_mean = float(np.mean(list(per_type.values())))
                by_val_vt[val_vt] = vt_mean
                detail_by_val_vt[val_vt] = {
                    "seed": s,
                    "mean_val_macro_MAE": vt_mean,
                    "per_type_val_macro_MAE": per_type,
                }
                for t in expected_types:
                    if runs[(cand, fold_name, s, t)]["stage1_hit_epoch_cap"]:
                        tag = f"{fold_name}/s{s}/{t}"
                        cand_capped.append(tag)
                        fold_capped.append(f"{cand}/{tag}")
            cand_scores[cand] = {
                "mean_val_macro_MAE": float(np.mean(list(by_val_vt.values()))),
                "by_val_vt": by_val_vt,
                "detail_by_val_vt": detail_by_val_vt,
                "types_hit_epoch_cap": cand_capped,
            }
        c0_score = cand_scores["C0"]["mean_val_macro_MAE"]
        if c0_score <= 0.0:
            raise SystemExit(f"{fold_name}: non-positive C0 validation macro MAE: {c0_score}")
        for cand in M2_10_CANDIDATES:
            cand_scores[cand]["rel_improvement_vs_c0"] = float(
                (c0_score - cand_scores[cand]["mean_val_macro_MAE"]) / c0_score
            )
        best_cand = min(M2_10_CANDIDATES, key=lambda c: cand_scores[c]["mean_val_macro_MAE"])
        best_imp = cand_scores[best_cand]["rel_improvement_vs_c0"]
        selected = (
            best_cand
            if (best_cand != "C0" and best_imp >= M2_10_MIN_REL_IMPROVEMENT)
            else "C0"
        )
        folds_report[fold_name] = {
            "heldout_vt": manifest["heldout_vt"],
            "reference_vt": manifest["reference_vt"],
            "validation_vt_by_seed": {str(s): vt for s, vt in val_vt_by_seed.items()},
            "selected_candidate": selected,
            "selected_hyperparams": dict(M2_10_CANDIDATES[selected]),
            "changed_from_c0": selected != "C0",
            "c0_val_macro_MAE": c0_score,
            "best_candidate": best_cand,
            "best_val_macro_MAE": cand_scores[best_cand]["mean_val_macro_MAE"],
            "best_rel_improvement_vs_c0": best_imp,
            "types_hit_epoch_cap": fold_capped,
            "candidate_scores": cand_scores,
        }
        print(
            f"[select] {fold_name}: C0={c0_score:.6f} best={best_cand} "
            f"({cand_scores[best_cand]['mean_val_macro_MAE']:.6f}, {best_imp * 100:+.2f}%) "
            f"-> selected={selected}",
            flush=True,
        )

    changed_folds = [f for f, d in folds_report.items() if d["changed_from_c0"]]
    report = {
        "purpose": "M2-10 validation-only per-fold hyperparameter selection (no test metrics read)",
        "runs_root": str(args.runs_root),
        "cache_stem": cache_stem,
        "types": list(expected_types),
        "seeds": list(M2_10_SEEDS),
        "min_rel_improvement": M2_10_MIN_REL_IMPROVEMENT,
        "candidates": {c: dict(hp) for c, hp in M2_10_CANDIDATES.items()},
        "n_runs_total": len(M2_10_CANDIDATES) * len(expected_keys),
        "changed_folds": changed_folds,
        "folds": folds_report,
    }
    out_path = args.out or (args.out_root / "m2_10_selection.json")
    trainer._write_json_atomic(out_path, report)
    print(f"[select] wrote {out_path}; changed_folds={changed_folds}", flush=True)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("aggregate", "select"))
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="directory searched recursively for per-type run folders")
    parser.add_argument("--method", default="mlp_l1", help="name used in the M1 tables")
    parser.add_argument("--exp", nargs="+", default=["E1", "E2", "E3"], choices=("E1", "E2", "E3"))
    parser.add_argument("--require-complete", action="store_true",
                        help="fail if any expected (manifest, seed) group is absent")
    parser.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    parser.add_argument("--cache-stem", default=None)
    parser.add_argument("--out-root", type=Path, default=REPO / "experiments/plan_v4/m1")
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--types", nargs="+", default=None,
                        help="select only: override M2-10 representative topology types")
    parser.add_argument("--out", type=Path, default=None,
                        help="select only: output json path (default <out-root>/m2_10_selection.json)")
    args = parser.parse_args(argv)
    if args.command == "select":
        cmd_select(args)
        return
    if args.types is not None or args.out is not None:
        raise SystemExit("--types and --out are only valid with select")
    if args.pred_root is None:
        args.pred_root = args.cache_dir / "m1_preds" / args.out_root.name
    if args.method in ("lut_linear", "lut_linear_logaxes", "ridge_log_quad", "ridge_log_linear",
                       "lgbm", "size_ratio", m1.REF_COPY) or args.method in m1.RATIO_VARIANTS \
            or m1.is_ridge_plus(args.method):
        raise SystemExit(f"--method {args.method} is an M1 baseline name; pick another")
    cmd_aggregate(args)


if __name__ == "__main__":
    main()
