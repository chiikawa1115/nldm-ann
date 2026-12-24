"""Plan v4 M2-02 / M2-05: train every per-type L1 MLP of the chosen experiments in one process.

`python scripts/plan_v4_m2_batch.py --exp E2 --seeds 11 --runs-root F:/nldm-ann-work/runs/mlp_l1`

One model per topology type, written to RUNS_ROOT/<manifest>/s<seed>/<type>/ in the layout that
`plan_v4_m2.py aggregate` reads. The cache index and the split are loaded once per
(manifest, seed) instead of once per type.

Defaults are the locked pre-tuning settings (EXPERIMENT_PLAN S3), not the defaults of
`plan_v4_train.py`. Restarting the same command continues where it stopped: a finished run
(`config.json` is written last) is skipped if its settings match and refused if they differ.
A failing type is logged to RUNS_ROOT/failures.jsonl and the batch goes on; exit code 1 at the end.

Refit floor (EXPERIMENT_PLAN S16, off by default): `--exp E2 --min-refit-updates 500 --open-test
--reuse-from OLD_ROOT` retrains only the models whose refit in OLD_ROOT was shorter than the floor
and copies the others, so the new RUNS_ROOT is complete for `aggregate`.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "4")  # unlimited OpenBLAS threads are 6-8x slower on the desktop

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import plan_v4_m1 as m1  # noqa: E402
import plan_v4_train as trainer  # noqa: E402
from plan_v4_splits import SEEDS  # noqa: E402

LOCKED = {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-5,
          "micro_batch": 1024, "epochs": 3000, "patience": 150}
FIXED = {"target_transform": "zscore", "select_best": "val", "max_train_rows": None,
         "vt_onehot": False, "no_refit": False}


def settings_of(args) -> dict:
    return {**{k: getattr(args, k) for k in LOCKED}, "no_test": args.no_test,
            "min_refit_updates": args.min_refit_updates}


def finished(run_dir: Path, settings: dict, manifest_sha: str, stem: str) -> bool:
    """True if this run is complete with the same settings; SystemExit if it is another run."""
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    want = {**settings, **FIXED, "manifest_sha256": manifest_sha, "cache_stem": stem}
    # runs made before S16 have no "min_refit_updates" key: they were trained without a floor
    have = {"min_refit_updates": 0, **config, "target_transform": config["target_transform"]["kind"]}
    differ = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if differ:
        raise SystemExit(f"{run_dir} was trained with other settings {differ}; "
                         "use another --runs-root")
    needed = ["metrics.json"] + ([] if settings["no_test"] else [trainer.TEST_PRED_FILE])
    return all((run_dir / name).exists() for name in needed)


def reuse_run(old_dir: Path, run_dir: Path, settings: dict, manifest_sha: str, stem: str) -> bool:
    """Copy a finished run made without the refit floor if the floor would not have changed it."""
    if not finished(old_dir, {**settings, "min_refit_updates": 0}, manifest_sha, stem):
        return False
    refit = json.loads((old_dir / "metrics.json").read_text(encoding="utf-8"))["refit"]
    needed = trainer.refit_epoch_count(refit["epochs"], refit["n_rows"], settings["micro_batch"],
                                       settings["min_refit_updates"])
    if needed > refit["epochs"]:
        return False
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "model.pt", trainer.TEST_PRED_FILE):
        shutil.copy2(old_dir / name, run_dir / name)
    config = json.loads((old_dir / "config.json").read_text(encoding="utf-8"))
    config.update(min_refit_updates=settings["min_refit_updates"], reused_from=str(old_dir))
    trainer._write_json_atomic(run_dir / "config.json", config)  # last, as in the trainer
    return True


def append_line(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def plan_groups(args) -> list[tuple[int, str, dict]]:
    """(seed, manifest name, manifest); one seed of every fold first, in --exp order."""
    manifests = [item for exp in args.exp for item in m1.load_manifests([exp])]
    if args.manifests:
        unknown = sorted(set(args.manifests) - {n for n, _ in manifests})
        if unknown:
            raise SystemExit(f"--manifests not in {args.exp}: {unknown}")
        manifests = [(n, m) for n, m in manifests if n in args.manifests]
    return [(seed, n, m) for seed in args.seeds for n, m in manifests if m1.run_seeds(m, [seed])]


def run_batch(args) -> int:
    settings = settings_of(args)
    if args.min_refit_updates and ("E1" in args.exp or args.no_test):
        raise SystemExit("--min-refit-updates only changes the E2 refit: "
                         "use it with --exp E2 and without --no-test")
    if args.reuse_from and not (args.min_refit_updates and args.reuse_from.is_dir()):
        raise SystemExit("--reuse-from needs --min-refit-updates and an existing runs root")
    changed = {k: settings[k] for k in LOCKED if settings[k] != LOCKED[k]}
    if args.min_refit_updates:
        changed["min_refit_updates"] = args.min_refit_updates
    if changed and not args.no_test and not args.open_test:
        raise SystemExit(f"settings differ from the locked defaults {changed}: tune with --no-test, "
                         "and pass --open-test only for the one configuration already selected")
    groups = plan_groups(args)
    if not groups:
        raise SystemExit("nothing to run for this --exp / --seeds / --manifests")
    print(f"[plan] {len(groups)} (manifest, seed) groups; settings {settings}", flush=True)
    if args.dry_run:
        for seed, name, _ in groups:
            print(f"[plan] {name} s{seed}")
        return 0

    n_done = n_skipped = n_failed = n_reused = 0
    capped: list[str] = []
    for i, (seed, name, _) in enumerate(groups, 1):
        t_group = time.perf_counter()
        manifest_path = m1.MANIFEST_DIR / f"{name}.json"
        context = trainer.load_context(args.cache_dir, manifest_path, seed, args.cache_stem)
        sha = hashlib.sha256(context.manifest_bytes).hexdigest()
        types = sorted(context.index["topology_type"].unique())
        if args.types:
            unknown = sorted(set(args.types) - set(types))
            if unknown:
                raise SystemExit(f"unknown topology types: {unknown}")
            types = [t for t in types if t in args.types]
        for topology in types:
            run_dir = args.runs_root / name / f"s{seed}" / topology
            tag = f"{name}/s{seed}/{topology}"
            if finished(run_dir, settings, sha, context.stem):
                n_skipped += 1
                continue
            if args.reuse_from and reuse_run(args.reuse_from / name / f"s{seed}" / topology, run_dir,
                                             settings, sha, context.stem):
                n_reused += 1
                continue
            try:
                metrics, _ = trainer.run_training(
                    cache_dir=args.cache_dir, cache_stem=args.cache_stem,
                    manifest_path=manifest_path, seed=seed, out_dir=run_dir, types=[topology],
                    device_str=args.device, context=context, **settings, **FIXED)
            except Exception as exc:  # one bad type must not lose an overnight batch
                n_failed += 1
                append_line(args.runs_root / "failures.jsonl",
                            {"run": tag, "error": repr(exc), "traceback": traceback.format_exc()})
                print(f"[FAILED] {tag}: {exc!r}", file=sys.stderr, flush=True)
                continue
            n_done += 1
            if metrics["stage1_hit_epoch_cap"]:
                capped.append(tag)
            append_line(args.runs_root / "batch_log.jsonl", {
                "run": tag, "total_seconds": metrics["total_seconds"],
                "best_epoch": metrics["best_epoch"], "epochs_run": metrics["epochs_run"],
                "stage1_hit_epoch_cap": metrics["stage1_hit_epoch_cap"]})
        del context
        gc.collect()
        print(f"[group {i}/{len(groups)}] {name} s{seed}: "
              f"{(time.perf_counter() - t_group) / 60:.1f} min", flush=True)
    reused = f", reused {n_reused}" if args.reuse_from else ""
    print(f"[batch] trained {n_done}, already finished {n_skipped}, failed {n_failed}{reused}",
          flush=True)
    if capped:
        print(f"[WARN] hit the epoch cap, do not report as converged: {capped}", file=sys.stderr)
    return 1 if n_failed else 0


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--exp", nargs="+", default=["E2", "E1"], choices=("E1", "E2"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=list(SEEDS))
    p.add_argument("--manifests", nargs="+", default=None, help="e.g. E2_SLVT; default all folds")
    p.add_argument("--types", nargs="+", default=None, help="default: every topology type")
    p.add_argument("--hidden-dims", nargs="+", type=int, default=LOCKED["hidden_dims"])
    p.add_argument("--lr", type=float, default=LOCKED["lr"])
    p.add_argument("--weight-decay", type=float, default=LOCKED["weight_decay"])
    p.add_argument("--micro-batch", type=int, default=LOCKED["micro_batch"])
    p.add_argument("--epochs", type=int, default=LOCKED["epochs"])
    p.add_argument("--patience", type=int, default=LOCKED["patience"])
    p.add_argument("--min-refit-updates", type=int, default=0,
                   help="E2 refit floor in optimizer updates (S16); 0 = off")
    p.add_argument("--reuse-from", type=Path, default=None,
                   help="runs root without the floor; copy its models that already reach the floor")
    p.add_argument("--no-test", action="store_true", help="validation only (hyperparameter tuning)")
    p.add_argument("--open-test", action="store_true",
                   help="allow test scoring with settings other than the locked defaults")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    p.add_argument("--cache-stem", default=None)
    raise SystemExit(run_batch(p.parse_args(argv)))


if __name__ == "__main__":
    main()
