"""Plan v4 M2-00: score per-type MLP runs the same way as the M1 baselines.

`python scripts/plan_v4_m2.py aggregate --runs-root DIR --method mlp_l1`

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
from plan_v4_splits import SEEDS  # noqa: E402

TEST_PRED_FILE = "test_pred.npz"
Y_TOL = 1e-3  # ps; the cache target is float32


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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("aggregate",))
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
    args = parser.parse_args(argv)
    if args.pred_root is None:
        args.pred_root = args.cache_dir / "m1_preds" / args.out_root.name
    if args.method in ("lut_linear", "lut_linear_logaxes", "ridge_log_quad", "ridge_log_linear",
                       "lgbm", "size_ratio", m1.REF_COPY) or args.method in m1.RATIO_VARIANTS \
            or m1.is_ridge_plus(args.method):
        raise SystemExit(f"--method {args.method} is an M1 baseline name; pick another")
    cmd_aggregate(args)


if __name__ == "__main__":
    main()
