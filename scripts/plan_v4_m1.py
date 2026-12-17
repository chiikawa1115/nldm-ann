"""PLAN v4 M1 runner: non-neural baselines on the locked manifests.

Usage (repo root, conda env nldm-v4):
  python scripts/plan_v4_m1.py lut                     # M1-01, E1 r50 x 5 seeds
  python scripts/plan_v4_m1.py ratio                   # M1-04, E2 VT ratio + E3 size scaling
  python scripts/plan_v4_m1.py ridge [--exp E1 E2 E3]  # M1-02
  python scripts/plan_v4_m1.py lgbm  [--exp E1 E2 E3] [--threads N]   # M1-03
  python scripts/plan_v4_m1.py refcopy                 # M1-06, E2 k=1 copy of the reference VT
  python scripts/plan_v4_m1.py ridgeplus --val-only --variant A B C  # M1-05 (E2 only), step 1:
                                                       # compare variants on the validation VT
  python scripts/plan_v4_m1.py ridgeplus --open-test [--variant C]  # step 2, only after the
                                                       # main version is locked on step 1
  python scripts/plan_v4_m1.py summary                 # tables + GO checks
Smoke: add `--types INV NAND2 --seeds 11 --out-root experiments/plan_v4/m1_smoke`.

Results are appended to <out-root>/<method>/<experiment>.jsonl (+ _per_cell.csv) and a run
already present is skipped, so an interrupted command can simply be re-run. Test predictions
go to data/cache/plan_v4/m1_preds/ (git-ignored) for later paired comparisons.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from plan_v4_baselines import (  # noqa: E402
    LGBM_BASE_PARAMS, LGBM_CONFIGS, LGBM_EARLY_STOP, LGBM_MAX_ROUNDS, RIDGE_ALPHAS, RidgeFit,
    apply_type_validation_floor, inverse_signed_log, kvt_table, lgbm_inverse, lgbm_target,
    lut_predict_all, macro_mae, predict_vt_ratio, reference_values, ridge_design, scope_metrics,
    signed_log, size_scaling_predict,
)
from plan_v4_data import TABLE_KEY, write_json  # noqa: E402
from plan_v4_splits import SEEDS, resolve_labels, resolve_split, validation_vt  # noqa: E402

MANIFEST_DIR = REPO / "experiments/plan_v4/manifests"
CALIBRATION = REPO / "experiments/plan_v4/E2_calibration_cells.json"
E2_REGIME = {"SLVT": "extrapolation", "LVT": "interpolation", "RVT": "interpolation",
             "SRAM": "extrapolation"}
MATCHED_ALL = "matched_all"  # E2: all 167 cells x rows whose point exists at the reference VT


# ----------------------------------------------------------------------------- data

class Cache:
    def __init__(self, cache_dir: Path, stem: str | None):
        from plan_v4_train import resolve_cache_stem  # torch import only when running
        index_meta = json.loads((MANIFEST_DIR / "manifest_index.json").read_text(encoding="utf-8"))
        sha = index_meta["provenance"]["dataset_sha256"]
        self.stem = resolve_cache_stem({"dataset_sha256": sha}, cache_stem=stem)
        self.meta = json.loads((cache_dir / f"{self.stem}.json").read_text(encoding="utf-8"))
        if self.meta["provenance"]["dataset_sha256"] != sha:
            raise SystemExit("feature cache was built from another dataset than the manifests")
        self.index = pd.read_parquet(cache_dir / f"{self.stem}_index.parquet")
        self.x = np.load(cache_dir / f"{self.stem}.npy", mmap_mode="r")
        self.y = np.load(cache_dir / f"{self.stem}_target.npy").astype(np.float64)
        if not (len(self.index) == self.x.shape[0] == len(self.y)
                and self.x.shape[1] == len(self.meta["columns"])):
            raise SystemExit("feature cache files disagree in shape")
        self.columns = {c: i for i, c in enumerate(self.meta["columns"])}
        self.types = self.index["topology_type"].to_numpy()
        self.type_rows = {t: np.flatnonzero(self.types == t) for t in np.unique(self.types)}
        self.cells = self.index["cell_base"].to_numpy()
        print(f"[cache] {self.stem} rows={len(self.y):,} cols={self.x.shape[1]}", flush=True)

    def features(self, rows: np.ndarray, names: list[str]) -> np.ndarray:
        cols = np.array([self.columns[c] for c in names])
        return np.asarray(self.x[rows][:, cols], dtype=np.float64)


def load_manifests(experiments: list[str]) -> list[tuple[str, dict]]:
    out = []
    for path in sorted(MANIFEST_DIR.glob("E*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["experiment"] not in experiments:
            continue
        if m["experiment"] == "E1" and m["point_test_ratio"] != 0.5:
            continue  # holdout 0.2 is cut (EXPERIMENT_PLAN 刪減)
        if m["experiment"] == "E3" and len(m["type_sizes"]) < 3:
            continue  # E3 keeps only types with >= 3 sizes
        out.append((path.stem, m))
    return out


def run_seeds(manifest: dict, seeds: list[int]) -> list[int]:
    if manifest["experiment"] == "E1":
        return [manifest["split_seed"]] if manifest["split_seed"] in seeds else []
    return list(seeds)


# ----------------------------------------------------------------------------- scopes

class Scopes:
    """Test-row subsets that every method is scored on (EXPERIMENT_PLAN Block 1/2)."""

    def __init__(self, cache: Cache):
        self.cache = cache
        self._memo: dict = {}
        cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
        self.cal_primary = sorted(cal["primary"]["cells"].values())
        sens = cal["sensitivity"]
        union = set(self.cal_primary) | set(sens["single_inv_all_families"])
        for key in ("two_per_family", "x1_drive"):
            for cells in sens[key].values():
                union |= set(cells)
        self.cal_union = sorted(union)
        l0 = pd.read_csv(MANIFEST_DIR / "L0_table_sample.csv", keep_default_na=False)
        l0_hash = set(pd.util.hash_pandas_object(l0[TABLE_KEY], index=False).to_numpy())
        idx_hash = pd.util.hash_pandas_object(cache.index[TABLE_KEY], index=False).to_numpy()
        self.l0_mask = np.isin(idx_hash, np.fromiter(l0_hash, dtype=np.uint64))
        n_l0 = pd.factorize(pd.MultiIndex.from_frame(cache.index.loc[self.l0_mask, TABLE_KEY]))[0]
        if n_l0.max() + 1 != len(l0):
            raise SystemExit(f"L0 sample: {n_l0.max() + 1} of {len(l0)} tables found in the cache")

    def test_rows(self, name: str, manifest: dict) -> np.ndarray:
        key = ("test", name)
        if key not in self._memo:
            labels = resolve_labels(self.cache.index, manifest)
            self._memo[key] = np.flatnonzero(labels == "test")
        return self._memo[key]

    def e2_reference(self, name: str, manifest: dict) -> np.ndarray:
        key = ("ref", name)
        if key not in self._memo:
            rows = self.test_rows(name, manifest)
            self._memo[key] = reference_values(self.cache.index, self.cache.y, rows,
                                               manifest["reference_vt"])
        return self._memo[key]

    def e3_size_pred(self, name: str, manifest: dict) -> np.ndarray:
        key = ("size", name)
        if key not in self._memo:
            c = self.cache
            rows = self.test_rows(name, manifest)
            type_rows = c.type_rows[manifest["topology_type"]]
            train = type_rows[c.cells[type_rows] != manifest["heldout_cell_base"]]
            self._memo[key] = size_scaling_predict(c.index, c.y, train, rows,
                                                   float(manifest["heldout_size"]))
        return self._memo[key]

    def masks(self, name: str, manifest: dict, extended: bool = False) -> dict[str, np.ndarray]:
        """Boolean masks over the manifest's test rows. `extended` adds scopes that only some
        methods report (E2 'matched_all': every cell, rows with a reference-VT counterpart;
        EXPERIMENT_PLAN Block 2 line 238, used by M1-05 Ridge+). It is off by default so the
        scopes recorded by M1-01..M1-04 stay exactly as before; the audit asks for it."""
        rows = self.test_rows(name, manifest)
        exp = manifest["experiment"]
        if exp == "E1":
            return {"all": np.ones(rows.size, bool), "l0_tables": self.l0_mask[rows]}
        if exp == "E2":
            matched = ~np.isnan(self.e2_reference(name, manifest))
            cells = self.cache.cells[rows]
            out = {"primary": matched & ~np.isin(cells, self.cal_primary),
                   "all": np.ones(rows.size, bool),
                   "common_ratio_sensitivity": matched & ~np.isin(cells, self.cal_union)}
            if extended:
                out[MATCHED_ALL] = matched
            return out
        if exp == "E3":
            return {"all": np.ones(rows.size, bool),
                    "size_matched": ~np.isnan(self.e3_size_pred(name, manifest))}
        raise ValueError(exp)


# ----------------------------------------------------------------------------- recording

def _plain(value):
    """json fallback for numpy scalars."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def read_jsonl(path: Path, repair: bool = False) -> list[dict]:
    """Records of a results file. A torn last line (interrupted write) is dropped, and with
    `repair` cut from the file; a bad line anywhere else is an error."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    records = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if any(rest.strip() for rest in lines[i + 1:]):
                raise SystemExit(f"{path}: corrupt line {i + 1} is not the last line")
            print(f"[warn] {path}: dropping torn last line (interrupted write)", flush=True)
            if repair:
                path.write_bytes(b"\n".join(lines[:i]) + (b"\n" if i else b""))
            break
    return records


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Recorder:
    """Write order per run: predictions (.npz) and per-cell table (.csv), each atomically, then
    one appended .jsonl line. The .jsonl line is the commit point: a run counts as done only
    when its line exists, and the side files of an unfinished run are overwritten on re-run."""

    def __init__(self, out_root: Path, method: str, experiment: str, pred_root: Path):
        self.dir = out_root / method
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.dir / f"{experiment}.jsonl"
        self.pred_dir = pred_root / method
        self.cell_dir = pred_root / method / "per_cell"
        self.method = method
        self.done = set()
        for r in read_jsonl(self.jsonl, repair=True):
            if r["run_id"] in self.done:
                raise SystemExit(f"{self.jsonl}: duplicate run_id {r['run_id']}")
            self.done.add(r["run_id"])

    def record(self, run_id: str, manifest_name: str, manifest: dict, seed, rows: np.ndarray,
               pred: np.ndarray, scopes: dict[str, np.ndarray], cache: Cache, info: dict,
               required: tuple[str, ...]) -> dict:
        y_true = cache.y[rows]
        finite = np.isfinite(pred)
        result = {"run_id": run_id, "method": self.method, "manifest": manifest_name,
                  "experiment": manifest["experiment"], "seed": seed, "info": info,
                  "n_test_rows": int(rows.size), "n_predicted": int(finite.sum()),
                  "check": {"mae_finite": float(np.abs(pred[finite] - y_true[finite]).mean())
                            if finite.any() else None},
                  "scopes": {}}
        for k in ("heldout_vt", "heldout_cell_base", "topology_type", "regime", "family"):
            if k in manifest:
                result[k] = manifest[k]
        if manifest["experiment"] == "E2":
            result["regime"] = E2_REGIME[manifest["heldout_vt"]]
        cell_frames = []
        for scope, mask in scopes.items():
            if not finite[mask].all():
                if scope in required:
                    raise SystemExit(f"{run_id}: missing predictions in required scope {scope}")
                result["scopes"][scope] = None
                continue
            sub = rows[mask]
            metrics, per_cell = scope_metrics(cache.index.iloc[sub], cache.y[sub], pred[mask])
            result["scopes"][scope] = metrics
            per_cell.insert(0, "scope", scope)
            per_cell.insert(0, "run_id", run_id)
            cell_frames.append(per_cell)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, rows=rows.astype(np.int64), pred=pred.astype(np.float64))
        _atomic_bytes(self.pred_dir / f"{run_id}.npz", buffer.getvalue())
        if cell_frames:
            frame = pd.concat(cell_frames, ignore_index=True)
            _atomic_bytes(self.cell_dir / f"{run_id}.csv",
                          frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        line = (json.dumps(result, sort_keys=True, default=_plain) + "\n").encode("utf-8")
        with self.jsonl.open("ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self.done.add(run_id)
        first = next((s for s in scopes if result["scopes"].get(s)), None)
        if first:
            m = result["scopes"][first]
            print(f"[{self.method}] {run_id} {first}: macro MAE {m['macro']['MAE']:.4f} ps, "
                  f"micro MAE {m['micro']['MAE']:.4f} ps, P99RE {m['macro']['P99RE_pct']:.2f}%",
                  flush=True)
        return result


# ----------------------------------------------------------------------------- M1-01 LUT

def cmd_lut(args, cache: Cache, scopes: Scopes) -> None:
    variants = {"lut_linear": False, "lut_linear_logaxes": True}
    recorders = {m: Recorder(args.out_root, m, "E1", args.pred_root) for m in variants}
    for name, manifest in load_manifests(["E1"]):
        for seed in run_seeds(manifest, args.seeds):
            run_id = f"{name}"
            rows = scopes.test_rows(name, manifest)
            test = np.zeros(len(cache.y), bool)
            test[rows] = True
            for method, log_axes in variants.items():
                if run_id in recorders[method].done:
                    continue
                t0 = time.perf_counter()
                pred, n_extrap = lut_predict_all(cache.index, cache.y, test, log_axes)
                info = {"known_points": "all non-test points of the table",
                        "axes": "log" if log_axes else "raw", "n_extrapolated": n_extrap,
                        "seconds": round(time.perf_counter() - t0, 2)}
                recorders[method].record(run_id, name, manifest, seed, rows, pred[rows],
                                         scopes.masks(name, manifest), cache, info,
                                         required=("all", "l0_tables"))


# ----------------------------------------------------------------------------- per-type training

def type_split(cache: Cache, manifest: dict, seed: int) -> tuple[np.ndarray, list[str]]:
    split = resolve_split(cache.index, manifest, seed)
    if manifest["experiment"] == "E2":
        return split, []
    return apply_type_validation_floor(cache.index, split, seed)


def train_types(manifest: dict, cache: Cache, only: list[str] | None) -> list[str]:
    types = [manifest["topology_type"]] if manifest["experiment"] == "E3" else sorted(cache.type_rows)
    return [t for t in types if only is None or t in only]


def per_type_runs(args, cache: Cache, scopes: Scopes, methods: list[str], fit_type,
                  prepare=None, required: tuple[str, ...] | None = None,
                  scope_names: tuple[str, ...] | None = None) -> None:
    """One model per topology type, two-stage (alpha / config chosen on validation, then refit
    on train + validation for E2). Optional extensions (all default to the M1-02/M1-03 behaviour):
      prepare(cache, scopes, name, manifest) -> (fit_kwargs, info_extra): called once per
          manifest, lazily; fit_kwargs are passed to fit_type, info_extra merged into the run
          info (plus the run's validation VT for E2);
      required: scopes that must be fully predicted (default 'all', plus 'primary' for E2);
      scope_names: the scopes to record, taken from Scopes.masks(..., extended=True)
          (default: every scope of Scopes.masks)."""
    from plan_v4_train import select_columns
    for exp in args.exp:
        recorders = {m: Recorder(args.out_root, m, exp, args.pred_root) for m in methods}
        for name, manifest in load_manifests([exp]):
            memo: dict = {}
            prepared = None
            if exp == "E3" and args.types and manifest["topology_type"] not in args.types:
                continue
            names = select_columns(cache.meta["groups"], manifest)
            for seed in run_seeds(manifest, args.seeds):
                run_id = f"{name}_s{seed}"
                if all(run_id in recorders[m].done for m in methods):
                    continue
                t0 = time.perf_counter()
                # E2 results depend on the seed only through the validation VT; the methods
                # are deterministic, so identical splits are computed once.
                share = (name, validation_vt(manifest, seed)) if exp == "E2" else None
                if share in memo:
                    preds, info = memo[share]
                    info = {**info, "reused_from_seed": info["computed_seed"]}
                else:
                    if prepare is not None and prepared is None:
                        prepared = prepare(cache, scopes, name, manifest)
                    fit_kwargs = prepared[0] if prepared is not None else {}
                    split, floored = type_split(cache, manifest, seed)
                    preds = {m: np.full(len(cache.y), np.nan) for m in methods}
                    per_type = {}
                    for topology in train_types(manifest, cache, args.types):
                        rows = cache.type_rows[topology]
                        part = {k: rows[split[rows] == k] for k in ("train", "validation", "test")}
                        if part["test"].size == 0:
                            continue
                        out, detail = fit_type(cache, names, part, exp == "E2", seed, args,
                                               **fit_kwargs)
                        for m in methods:
                            preds[m][part["test"]] = out[m]
                        per_type[topology] = detail
                    info = {"computed_seed": seed, "validation_floor_types": floored,
                            "per_type": per_type, "n_features": len(names),
                            "seconds": round(time.perf_counter() - t0, 2)}
                    if prepared is not None:
                        info.update(prepared[1])
                        if exp == "E2":
                            info["validation_vt"] = validation_vt(manifest, seed)
                    if share is not None:
                        memo[share] = (preds, info)
                rows = scopes.test_rows(name, manifest)
                if scope_names is None:
                    mask = scopes.masks(name, manifest)
                else:
                    full = scopes.masks(name, manifest, extended=True)
                    mask = {k: full[k] for k in scope_names}
                if args.types:  # smoke: score only rows of the selected types
                    keep = np.isin(cache.types[rows], args.types)
                    rows, mask = rows[keep], {k: v[keep] for k, v in mask.items()}
                req = (("all",) + (("primary",) if exp == "E2" else ())
                       if required is None else required)
                for m in methods:
                    if run_id not in recorders[m].done:
                        recorders[m].record(run_id, name, manifest, seed, rows, preds[m][rows],
                                            mask, cache, info_for(info, m), required=req)


def info_for(info: dict, method: str) -> dict:
    out = dict(info)
    out["per_type"] = {t: d.get(method, d) for t, d in info["per_type"].items()}
    return out


# ----------------------------------------------------------------------------- M1-02 Ridge-log

def ridge_fit_type(cache: Cache, names: list[str], part: dict, refit: bool, seed: int, args):
    x = {k: cache.features(v, names) for k, v in part.items()}
    y = {k: cache.y[v] for k, v in part.items()}
    cells_val = cache.cells[part["validation"]]
    out, detail = {}, {}
    for kind in ("quad", "linear"):
        method = f"ridge_log_{kind}"
        design = {k: ridge_design(v, names, kind)[0] for k, v in x.items()}
        fit = RidgeFit(design["train"], signed_log(y["train"]))
        scores = []
        for alpha in RIDGE_ALPHAS:
            pred, _ = inverse_signed_log(fit.predict(design["validation"], alpha))
            scores.append(macro_mae(cells_val, np.abs(pred - y["validation"])))
        alpha = RIDGE_ALPHAS[int(np.argmin(scores))]
        if refit:
            fit = RidgeFit(np.vstack([design["train"], design["validation"]]),
                           signed_log(np.concatenate([y["train"], y["validation"]])))
        pred, clipped = inverse_signed_log(fit.predict(design["test"], alpha))
        out[method] = pred
        detail[method] = {"alpha": alpha, "val_macro_MAE": float(min(scores)),
                          "n_columns": int(fit.keep.sum()), "null_dims": fit.null_dims,
                          "clipped": clipped,
                          "refit_train_plus_validation": refit,
                          "n_train": int(part["train"].size), "n_val": int(part["validation"].size)}
    return out, detail


def cmd_ridge(args, cache: Cache, scopes: Scopes) -> None:
    per_type_runs(args, cache, scopes, ["ridge_log_quad", "ridge_log_linear"], ridge_fit_type)


# ----------------------------------------------------------------------------- M1-03 LightGBM

def lgbm_fit_type(cache: Cache, names: list[str], part: dict, refit: bool, seed: int, args):
    import lightgbm as lgb
    x = {k: cache.features(v, names).astype(np.float32) for k, v in part.items()}
    y = {k: cache.y[v] for k, v in part.items()}
    cells_val = cache.cells[part["validation"]]
    params = {**LGBM_BASE_PARAMS, "seed": seed, "num_threads": args.threads}
    best = None
    trials = []
    for kind, leaves in LGBM_CONFIGS:
        p = {**params, "num_leaves": leaves}
        train = lgb.Dataset(x["train"], lgbm_target(y["train"], kind), free_raw_data=False,
                            params=p)
        valid = lgb.Dataset(x["validation"], lgbm_target(y["validation"], kind), reference=train,
                            params=p)
        booster = lgb.train(p, train, num_boost_round=LGBM_MAX_ROUNDS, valid_sets=[valid],
                            callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False)])
        pred, _ = lgbm_inverse(booster.predict(x["validation"],
                                               num_iteration=booster.best_iteration), kind)
        score = macro_mae(cells_val, np.abs(pred - y["validation"]))
        trials.append({"target": kind, "num_leaves": leaves, "val_macro_MAE": score,
                       "best_iteration": int(booster.best_iteration)})
        if best is None or score < best[0]:
            best = (score, kind, leaves, booster)
    score, kind, leaves, booster = best
    if refit:
        p = {**params, "num_leaves": leaves}
        data = lgb.Dataset(np.vstack([x["train"], x["validation"]]),
                           lgbm_target(np.concatenate([y["train"], y["validation"]]), kind),
                           params=p)
        booster = lgb.train(p, data, num_boost_round=booster.best_iteration)
        pred, clipped = lgbm_inverse(booster.predict(x["test"]), kind)
    else:
        pred, clipped = lgbm_inverse(booster.predict(x["test"],
                                                     num_iteration=booster.best_iteration), kind)
    detail = {"chosen": {"target": kind, "num_leaves": leaves}, "trials": trials,
              "clipped": clipped, "refit_train_plus_validation": refit,
              "n_train": int(part["train"].size), "n_val": int(part["validation"].size)}
    return {"lgbm": pred}, detail


def cmd_lgbm(args, cache: Cache, scopes: Scopes) -> None:
    per_type_runs(args, cache, scopes, ["lgbm"], lgbm_fit_type)


# ----------------------------------------------------------------------------- M1-04 ratio scaling

def cmd_ratio(args, cache: Cache, scopes: Scopes) -> None:
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    sens = cal["sensitivity"]
    flat = lambda d: sorted(c for cells in d.values() for c in cells)  # noqa: E731
    variants = {
        "vt_ratio": (sorted(cal["primary"]["cells"].values()), cal["k_vt"]["groups"]),
        "vt_ratio_sens_two_per_family": (flat(sens["two_per_family"]), cal["k_vt"]["groups"]),
        "vt_ratio_sens_x1_drive": (flat(sens["x1_drive"]), cal["k_vt"]["groups"]),
        "vt_ratio_sens_single_inv": (sens["single_inv_all_families"],
                                     sens["single_inv_all_families_groups"]),
    }
    recorders = {m: Recorder(args.out_root, m, "E2", args.pred_root) for m in variants}
    for name, manifest in load_manifests(["E2"]):
        rows = scopes.test_rows(name, manifest)
        y_ref = scopes.e2_reference(name, manifest)
        matched = ~np.isnan(y_ref)
        masks = scopes.masks(name, manifest)
        for method, (cells, groups) in variants.items():
            if name in recorders[method].done:
                continue
            table, match = kvt_table(cache.index, cache.y, manifest["heldout_vt"],
                                     manifest["reference_vt"], cells, groups,
                                     ref_floor=cal["k_vt"]["ref_floor_ps"])
            if match["match_rate"] != 1.0:
                raise SystemExit(f"{name} {method}: calibration match rate {match}")
            expected = 24 if groups == cal["k_vt"]["groups"] else 6
            if len(table) != expected:
                raise SystemExit(f"{name} {method}: {len(table)} k_vt groups, expected {expected}")
            pred = np.full(rows.size, np.nan)
            pred[matched] = predict_vt_ratio(cache.index, rows[matched], y_ref[matched],
                                             table, groups)
            # The calibration cells' own held-out VT data set k_vt: never keep their predictions,
            # not even in the saved .npz used for later paired comparisons.
            pred[np.isin(cache.cells[rows], cells)] = np.nan
            # never the 'all' scope: it contains the calibration cells whose held-out VT data
            # estimated k_vt (EXPERIMENT_PLAN Block 2 評分排除)
            use = {k: masks[k] for k in (("primary", "common_ratio_sensitivity")
                                         if method == "vt_ratio" else ("common_ratio_sensitivity",))}
            info = {"calibration_cells": cells, "groups": groups, "match": match,
                    "reference_match_rate": float(matched.mean()),
                    "k_vt": table.to_dict(orient="records"),
                    "note": "deterministic; identical for every seed"}
            req = ("primary",) if method == "vt_ratio" else ("common_ratio_sensitivity",)
            recorders[method].record(name, name, manifest, None, rows, pred, use, cache, info,
                                     required=req)
    rec = Recorder(args.out_root, "size_ratio", "E3", args.pred_root)
    for name, manifest in load_manifests(["E3"]):
        if name in rec.done:
            continue
        rows = scopes.test_rows(name, manifest)
        pred = scopes.e3_size_pred(name, manifest)
        info = {"model": "per point key: delay = a + b/size over the type's training sizes",
                "training_sizes": [s for s in manifest["type_sizes"]
                                   if s != manifest["heldout_size"]],
                "size_match_rate": float(np.isfinite(pred).mean()),
                "note": "deterministic; identical for every seed"}
        rec.record(name, name, manifest, None, rows, pred, scopes.masks(name, manifest), cache,
                   info, required=("size_matched",))


# ----------------------------------------------------------------------------- M1-06 copy reference

def cmd_refcopy(args, cache: Cache, scopes: Scopes) -> None:
    """Tier 2 floor: predict the held-out VT's delay as the same point's delay at the reference VT
    (k = 1, no calibration cells, no fitting). Deterministic, identical for every seed. Scored on
    the same 'primary' (163 cells) and 'common_ratio_sensitivity' scopes as vt_ratio so the two
    can be paired cell by cell; never on 'all' (rows without a reference are NaN)."""
    rec = Recorder(args.out_root, REF_COPY, "E2", args.pred_root)
    for name, manifest in load_manifests(["E2"]):
        if name in rec.done:
            continue
        rows = scopes.test_rows(name, manifest)
        pred = scopes.e2_reference(name, manifest).copy()
        masks = scopes.masks(name, manifest)
        use = {k: masks[k] for k in ("primary", "common_ratio_sensitivity")}
        info = {"tier": 2, "reference_vt": manifest["reference_vt"],
                "reference_match_rate": float(np.isfinite(pred).mean()),
                "model": "delay(heldout VT) := delay(reference VT) at the same point key",
                "note": "deterministic; identical for every seed"}
        rec.record(name, name, manifest, None, rows, pred, use, cache, info,
                   required=("primary",))


# ----------------------------------------------------------------------------- M1-05 Ridge+

# LIBMixer-style Ridge+ (adapted, docs/experiment-plan/RIDGEPLUS_SPEC.md). Tier 2: uses the target
# cell's own delay table at the reference VT, no sample of the held-out VT. With
# r = signed_log(y) - signed_log(y_ref) and slog_ref = signed_log(y_ref):
#   A: residual only   (target r,            features = E2 columns)
#   B: input only      (target signed_log(y), features = E2 columns + slog_ref)
#   C: both (S15 draft; the default and the intended main version, pending the user's lock)
# Each variant is recorded as its own method / output directory, ridge_plus_<variant>, so the
# three never overwrite each other; ridge_plus_C is the main version, A and B are comparisons.
RIDGE_PLUS_VARIANTS = {"A": (True, False), "B": (False, True), "C": (True, True)}  # (residual, input)
RIDGE_PLUS_PREFIX = "ridge_plus"
RIDGE_PLUS_MAIN = "C"
RIDGE_PLUS_SCOPES = ("primary", "common_ratio_sensitivity", MATCHED_ALL)  # never 'all' (spec 3.6)
REF_INPUT = "slog_ref"


def ridge_plus_method(variant: str) -> str:
    return f"{RIDGE_PLUS_PREFIX}_{variant}"


def is_ridge_plus(method: str) -> bool:
    return method.startswith(RIDGE_PLUS_PREFIX + "_")


def ridgeplus_target(y: np.ndarray, s_ref: np.ndarray, residual: bool) -> np.ndarray:
    return signed_log(y) - s_ref if residual else signed_log(y)


def ridgeplus_restore(u: np.ndarray, s_ref: np.ndarray, residual: bool) -> tuple[np.ndarray, int]:
    """Model output (signed_log domain) back to ps; LOG_CLIP as in every other Ridge model."""
    return inverse_signed_log(u + s_ref if residual else u)


def ridgeplus_prepare(cache: Cache, scopes: Scopes, name: str, manifest: dict):
    """Per manifest: y_ref for every cache row, built only from rows of the reference VT (a
    training VT in every fold and never a validation VT)."""
    ref_vt = manifest["reference_vt"]
    if ref_vt == manifest["heldout_vt"]:
        raise SystemExit(f"{name}: reference VT {ref_vt} is the held-out VT")
    if ref_vt in {validation_vt(manifest, s) for s in SEEDS}:
        raise SystemExit(f"{name}: reference VT {ref_vt} can be a validation VT")
    is_ref = (cache.index["vt_class"] == ref_vt).to_numpy()
    test = scopes.test_rows(name, manifest)
    if is_ref[test].any():
        raise SystemExit(f"{name}: reference-VT rows inside the test rows")
    y_ref = reference_values(cache.index, cache.y, np.arange(len(cache.y)), ref_vt)
    info = {"tier": 2, "reference_vt": ref_vt,
            "reference_match_rate": float(np.isfinite(y_ref[test]).mean()),
            "main_variant": RIDGE_PLUS_MAIN,
            "model": "LIBMixer-style Ridge+ (adapted): quad ridge per topology type on signed_log, "
                     "reference = same point key at reference_vt"}
    return {"y_ref": y_ref, "is_ref": is_ref}, info


def _ridgeplus_block(cache: Cache, names: list[str], rows: np.ndarray, y_ref: np.ndarray,
                     with_input: bool) -> tuple[np.ndarray, np.ndarray]:
    """quad design (optionally with slog_ref as an extra 'other' column) and slog_ref."""
    s_ref = signed_log(y_ref[rows])
    x, cols = cache.features(rows, names), list(names)
    if with_input:
        x, cols = np.column_stack([x, s_ref]), cols + [REF_INPUT]
    return ridge_design(x, cols, "quad")[0], s_ref


def ridgeplus_fit_type(cache: Cache, names: list[str], part: dict, refit: bool, seed: int, args,
                       y_ref: np.ndarray, is_ref: np.ndarray):
    """ridge_fit_type's quad branch with the Ridge+ target / input / restore. Train and
    validation rows without a reference are dropped (counted); test rows without one get NaN.
    Without part['test'] (--val-only) the stage-1 validation predictions of the matched
    validation rows are returned instead, and nothing is refit.
    Memory: the designs with and without slog_ref are both kept when A and C/B run together
    (about twice ridge_fit_type's peak); run the variants separately if a large type is tight."""
    matched = {k: v[~np.isnan(y_ref[v])] for k, v in part.items()}
    dropped = {k: int(part[k].size - matched[k].size) for k in ("train", "validation")}
    if matched["train"].size == 0 or matched["validation"].size == 0:
        topology = cache.types[np.concatenate(list(part.values()))[0]]
        raise SystemExit(f"Ridge+: type {topology}, seed {seed}: no train or validation rows "
                         f"with a reference (rows {[(k, v.size) for k, v in part.items()]}, "
                         f"dropped unmatched {dropped})")
    y = {k: cache.y[matched[k]] for k in ("train", "validation")}
    cells_val = cache.cells[matched["validation"]]
    blocks: dict = {}
    out, detail = {}, {}
    for variant in args.variant:
        residual, with_input = RIDGE_PLUS_VARIANTS[variant]
        method = ridge_plus_method(variant)
        if with_input not in blocks:
            blocks[with_input] = {k: _ridgeplus_block(cache, names, r, y_ref, with_input)
                                  for k, r in matched.items() if r.size}
        b = blocks[with_input]
        fit = RidgeFit(b["train"][0], ridgeplus_target(y["train"], b["train"][1], residual))
        scores = []
        for alpha in RIDGE_ALPHAS:
            pred, _ = ridgeplus_restore(fit.predict(b["validation"][0], alpha),
                                        b["validation"][1], residual)
            scores.append(macro_mae(cells_val, np.abs(pred - y["validation"])))
        best = int(np.argmin(scores))
        alpha = RIDGE_ALPHAS[best]
        d = {"variant": variant, "residual": residual, "reference_input": with_input,
             "alpha": alpha, "val_macro_MAE": float(scores[best]),
             "val_scores": [float(s) for s in scores],
             "n_train": int(matched["train"].size), "n_val": int(matched["validation"].size),
             "n_ref_rows_train": int(is_ref[matched["train"]].sum()),
             "n_dropped_unmatched": dropped}
        if "test" not in part:  # --val-only: stage 1 only, no test rows touched
            out[method], _ = ridgeplus_restore(fit.predict(b["validation"][0], alpha),
                                               b["validation"][1], residual)
            d.update({"n_columns": int(fit.keep.sum()), "null_dims": fit.null_dims})
            detail[method] = d
            continue
        n_stage2, n_ref_stage2 = d["n_train"], d["n_ref_rows_train"]
        if refit:
            fit = RidgeFit(np.vstack([b["train"][0], b["validation"][0]]),
                           ridgeplus_target(np.concatenate([y["train"], y["validation"]]),
                                            np.concatenate([b["train"][1], b["validation"][1]]),
                                            residual))
            n_stage2 += d["n_val"]
            n_ref_stage2 += int(is_ref[matched["validation"]].sum())
        pred = np.full(part["test"].size, np.nan)
        clipped = 0
        if "test" in b:
            have = ~np.isnan(y_ref[part["test"]])
            pred[have], clipped = ridgeplus_restore(fit.predict(b["test"][0], alpha),
                                                    b["test"][1], residual)
        out[method] = pred
        d.update({"n_columns": int(fit.keep.sum()), "null_dims": fit.null_dims,
                  "clipped": clipped, "refit_train_plus_validation": refit,
                  "n_stage2": n_stage2, "n_ref_rows_stage2": n_ref_stage2,
                  "n_test_unmatched": int(part["test"].size - matched["test"].size)})
        detail[method] = d
    return out, detail


def cmd_ridgeplus(args, cache: Cache, scopes: Scopes) -> None:
    """M1-05 (E2 only). Scored on primary / common_ratio_sensitivity / matched_all, never 'all'
    (rows without a reference have no prediction); 'primary' must be complete.
    Test gate (spec 3.2, 5.1-1, 5.1-7): the held-out VT is scored only with --open-test, i.e.
    after the main version was locked on --val-only. Which variants are opened is the user's
    choice; the gate does not pick one."""
    if args.exp_given not in (None, ["E2"]):
        raise SystemExit("ridgeplus runs on E2 only")
    args.exp = ["E2"]
    args.variant = list(dict.fromkeys(args.variant))  # de-duplicated, order kept
    if args.val_only:
        cmd_ridgeplus_val_only(args, cache, scopes)
        return
    if not args.open_test:
        raise SystemExit("ridgeplus: no test metric before the main version is locked. Compare "
                         "the variants with `ridgeplus --val-only --variant A B C`, lock the main "
                         "version, then score the held-out VT with `ridgeplus --open-test "
                         "--variant <locked>` (spec 5.1-7)")
    per_type_runs(args, cache, scopes, [ridge_plus_method(v) for v in args.variant],
                  ridgeplus_fit_type, prepare=ridgeplus_prepare, required=("primary",),
                  scope_names=RIDGE_PLUS_SCOPES)


def cmd_ridgeplus_val_only(args, cache: Cache, scopes: Scopes) -> None:
    """Variant comparison before the main version is locked (spec 5.1-7): stage 1 only, macro
    MAE on the validation VT per type and pooled, beside k=1 (copy the reference) on the same
    validation rows. Never fits, predicts or scores the held-out VT, never reads its labels and
    writes no result file but one json."""
    from plan_v4_train import select_columns
    report = {"purpose": "M1-05 Ridge+ variant comparison on the validation VT only; "
                         "no test rows used, no test metric computed",
              "variants": args.variant, "main_variant_default": RIDGE_PLUS_MAIN,
              "types": args.types, "seeds": args.seeds, "folds": {}}
    for name, manifest in load_manifests(["E2"]):
        fit_kwargs, prep_info = ridgeplus_prepare(cache, scopes, name, manifest)
        y_ref = fit_kwargs["y_ref"]
        names = select_columns(cache.meta["groups"], manifest)
        by_vt: dict[str, list[int]] = {}
        for seed in args.seeds:
            by_vt.setdefault(validation_vt(manifest, seed), []).append(seed)
        fold = {"reference_vt": prep_info["reference_vt"], "validation": {}}
        for valvt, seeds in by_vt.items():
            seed = seeds[0]
            split = resolve_split(cache.index, manifest, seed)
            per_type = {}
            pooled_rows = []
            pooled_err: dict[str, list] = {ridge_plus_method(v): [] for v in args.variant}
            for topology in train_types(manifest, cache, args.types):
                rows = cache.type_rows[topology]
                part = {k: rows[split[rows] == k] for k in ("train", "validation")}
                if part["train"].size == 0 or part["validation"].size == 0:
                    continue
                out, detail = ridgeplus_fit_type(cache, names, part, False, seed, args, **fit_kwargs)
                val_rows = part["validation"][~np.isnan(y_ref[part["validation"]])]
                y_val = cache.y[val_rows]
                entry = {"ref_copy_k1_val_macro_MAE":
                         macro_mae(cache.cells[val_rows], np.abs(y_ref[val_rows] - y_val))}
                for m, d in detail.items():
                    entry[m] = d
                    pooled_err[m].append(np.abs(out[m] - y_val))
                per_type[topology] = entry
                pooled_rows.append(val_rows)
            if not pooled_rows:
                continue
            rows = np.concatenate(pooled_rows)
            cells = cache.cells[rows]
            overall = {"ref_copy_k1": macro_mae(cells, np.abs(y_ref[rows] - cache.y[rows]))}
            for m, errs in pooled_err.items():
                overall[m] = macro_mae(cells, np.concatenate(errs))
            fold["validation"][valvt] = {"seeds": seeds, "n_val_rows": int(rows.size),
                                         "n_val_cells": int(len(np.unique(cells))),
                                         "val_macro_MAE": overall, "per_type": per_type}
            print(f"[ridgeplus val-only] {name} validation {valvt}: "
                  + ", ".join(f"{k} {v:.4f}" for k, v in overall.items()), flush=True)
        report["folds"][name] = fold
    path = args.val_out or args.out_root / "ridge_plus_val_only.json"
    write_json(path, json.loads(json.dumps(report, default=_plain)))
    print(f"[ridgeplus val-only] wrote {path}", flush=True)


# ----------------------------------------------------------------------------- summary

SUMMARY_METRICS = ("MAE", "RMSE", "P90RE_pct", "P99RE_pct", "R2")


def all_records(out_root: Path) -> list[dict]:
    return [r for path in sorted(out_root.glob("*/E*.jsonl")) for r in read_jsonl(path)]


def _validation_vt_of(record: dict, e2_manifests: dict[str, dict]) -> str | None:
    """E2: the training VT a seed used as validation (None for seed-free methods / non-E2)."""
    if record["experiment"] != "E2" or record.get("seed") is None:
        return None
    manifest = e2_manifests.get(record["manifest"])
    if manifest is None:
        return None
    try:
        return validation_vt(manifest, int(record["seed"]))
    except ValueError:  # seed not in SEEDS (unit tests with ad-hoc seeds)
        return None


def _rows_for_summary(records: list[dict]) -> pd.DataFrame:
    rows = []
    e2_manifests = dict(load_manifests(["E2"]))
    for r in records:
        for scope, m in r["scopes"].items():
            if m is None:
                continue
            row = {"method": r["method"], "experiment": r["experiment"], "scope": scope,
                   "run_id": r["run_id"], "seed": r["seed"], "regime": r.get("regime"),
                   "fold": r.get("heldout_vt") or r.get("heldout_cell_base") or r["manifest"],
                   "valvt": _validation_vt_of(r, e2_manifests),
                   "n": m["micro"]["n"], "n_cells": m["macro"]["n_groups"]}
            for k in SUMMARY_METRICS:
                row[f"macro_{k}"] = m["macro"][k]
                row[f"micro_{k}"] = m["micro"][k]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """E1: mean/SD over seeds. E2/E3: per seed, mean over the folds of each regime, then mean/SD
    over seeds (seed-independent methods have one value). Micro MAE pooled by row count."""
    frame = frame.copy()
    frame["regime"] = frame["regime"].fillna("all")
    frame["seed"] = frame["seed"].fillna(-1)
    frame["w_micro_MAE"] = frame["micro_MAE"] * frame["n"]
    keys = ["method", "experiment", "scope", "regime"]
    per_seed = frame.groupby(keys + ["seed"]).agg(
        folds=("fold", "nunique"), n=("n", "sum"), w=("w_micro_MAE", "sum"),
        macro_MAE=("macro_MAE", "mean"), macro_P90RE_pct=("macro_P90RE_pct", "mean"),
        macro_P99RE_pct=("macro_P99RE_pct", "mean"), macro_R2=("macro_R2", "mean")).reset_index()
    per_seed["micro_MAE"] = per_seed["w"] / per_seed["n"]
    out = per_seed.groupby(keys).agg(
        seeds=("seed", "nunique"), folds=("folds", "max"),
        macro_MAE=("macro_MAE", "mean"), macro_MAE_sd=("macro_MAE", "std"),
        micro_MAE=("micro_MAE", "mean"), macro_P90RE_pct=("macro_P90RE_pct", "mean"),
        macro_P99RE_pct=("macro_P99RE_pct", "mean"), macro_R2=("macro_R2", "mean")).reset_index()
    return out.sort_values(keys)


def summarize_e2_equal_valvt(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E2 macro MAE with the two validation VTs weighted equally (Fable review 2026-12-16).

    `summarize` averages over seeds, but seeds 11/37/71 share one validation VT and 23/53 the
    other, so its E2 number is a 3:2 weighting of two deterministic results. Here each
    (method, scope, regime, fold, validation VT) is averaged over its seeds first, then the
    validation VTs of a fold get equal weight, then the folds of a regime are averaged.
    Seed-free methods (no validation VT) are not listed; their summary row is already exact.
    Returns (per-fold table, per-regime table)."""
    cols_fold = ["method", "scope", "regime", "fold", "valvt_count", "macro_MAE_eq_valvt"]
    cols_reg = ["method", "scope", "regime", "folds", "macro_MAE_eq_valvt"]
    if "valvt" not in frame.columns:
        return pd.DataFrame(columns=cols_fold), pd.DataFrame(columns=cols_reg)
    e2 = frame[(frame["experiment"] == "E2") & frame["valvt"].notna()].copy()
    if e2.empty:
        return pd.DataFrame(columns=cols_fold), pd.DataFrame(columns=cols_reg)
    e2["regime"] = e2["regime"].fillna("all")
    per_vt = (e2.groupby(["method", "scope", "regime", "fold", "valvt"])["macro_MAE"]
              .mean().reset_index())
    per_fold = (per_vt.groupby(["method", "scope", "regime", "fold"])["macro_MAE"]
                .agg(valvt_count="count", macro_MAE_eq_valvt="mean").reset_index())
    per_regime = (per_fold.groupby(["method", "scope", "regime"])["macro_MAE_eq_valvt"]
                  .agg(folds="count", macro_MAE_eq_valvt="mean").reset_index())
    return per_fold[cols_fold], per_regime[cols_reg]


def expected_runs() -> dict[tuple[str, str], int]:
    n = {e: len(load_manifests([e])) for e in ("E1", "E2", "E3")}
    out = {("lut_linear", "E1"): n["E1"], ("lut_linear_logaxes", "E1"): n["E1"]}
    for m in ("ridge_log_quad", "ridge_log_linear", "lgbm"):
        out[(m, "E1")] = n["E1"]
        out[(m, "E2")] = n["E2"] * len(SEEDS)
        out[(m, "E3")] = n["E3"] * len(SEEDS)
    for m in RATIO_VARIANTS:
        out[(m, "E2")] = n["E2"]
    out[("size_ratio", "E3")] = n["E3"]
    return out


RATIO_VARIANTS = ("vt_ratio", "vt_ratio_sens_two_per_family", "vt_ratio_sens_x1_drive",
                  "vt_ratio_sens_single_inv")
REF_COPY = "ref_copy"  # M1-06; optional in the summary until it has been run


def required_scopes(method: str, experiment: str) -> tuple[str, ...]:
    """Scopes that must be present and fully predicted for every run of a method."""
    if experiment == "E1":
        return ("all", "l0_tables")
    if experiment == "E2":
        if is_ridge_plus(method):
            return RIDGE_PLUS_SCOPES
        if method in ("vt_ratio", REF_COPY):
            return ("primary", "common_ratio_sensitivity")
        if method in RATIO_VARIANTS:
            return ("common_ratio_sensitivity",)
        return ("primary", "all", "common_ratio_sensitivity")
    if method == "size_ratio":
        return ("size_matched",)
    return ("all", "size_matched")


def _calibration_cells(method: str) -> list[str]:
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    sens = cal["sensitivity"]
    return {"vt_ratio": list(cal["primary"]["cells"].values()),
            "vt_ratio_sens_two_per_family": [c for v in sens["two_per_family"].values() for c in v],
            "vt_ratio_sens_x1_drive": [c for v in sens["x1_drive"].values() for c in v],
            "vt_ratio_sens_single_inv": list(sens["single_inv_all_families"])}.get(method, [])


def audit_records(records: list[dict], cache: Cache | None, args) -> tuple[list[str], int, list]:
    """GO checks: completeness, uniqueness, finiteness, scope invariants, recomputed metrics."""
    problems, clipped = [], []
    seen: dict = {}
    for r in records:
        key = (r["method"], r["experiment"], r["run_id"])
        seen[key] = seen.get(key, 0) + 1
        for scope in required_scopes(r["method"], r["experiment"]):
            if r["scopes"].get(scope) is None:
                problems.append(f"{r['method']} {r['run_id']}: required scope {scope} missing")
        if is_ridge_plus(r["method"]) and "all" in r["scopes"]:
            problems.append(f"{r['method']} {r['run_id']}: Ridge+ must not report the 'all' scope")
        for scope, m in r["scopes"].items():
            if m is None:
                continue
            for part in ("micro", "macro"):
                for k in SUMMARY_METRICS:
                    if not np.isfinite(m[part][k]):
                        problems.append(f"{r['method']} {r['run_id']} {scope}: {part} {k} "
                                        f"= {m[part][k]}")
        for topology, detail in (r["info"].get("per_type") or {}).items():
            if detail.get("clipped"):
                clipped.append((r["method"], r["run_id"], topology, detail["clipped"]))
    problems += [f"{k[0]} {k[2]}: recorded {n} times" for k, n in seen.items() if n > 1]
    found: dict = {}
    for k in seen:
        found[k[:2]] = found.get(k[:2], 0) + 1
    for key, n in expected_runs().items():
        if found.get(key, 0) != n:
            problems.append(f"{key[0]} {key[1]}: {found.get(key, 0)} of {n} runs")
    # Optional until run (M1-06 ref_copy, M1-05 ridge_plus_<variant>); complete once present.
    n_e2 = len(load_manifests(["E2"]))
    optional = {(REF_COPY, "E2"): n_e2}
    optional.update({(ridge_plus_method(v), "E2"): n_e2 * len(SEEDS) for v in RIDGE_PLUS_VARIANTS})
    for key, n in optional.items():
        if found.get(key, 0) not in (0, n):
            problems.append(f"{key[0]} {key[1]}: {found[key]} of {n} runs")
    problems += [f"{m} {e}: Ridge+ is an E2-only method" for (m, e) in found
                 if is_ridge_plus(m) and e != "E2"]
    problems += [f"{m} {e}: unknown Ridge+ variant" for (m, e) in found
                 if is_ridge_plus(m) and (m, "E2") not in optional]
    if cache is None:
        return problems, 0, clipped
    scopes = Scopes(cache)
    manifests = dict(load_manifests(["E1", "E2", "E3"]))
    checked = 0
    for r in records:
        tag = f"{r['method']} {r['run_id']}"
        manifest = manifests[r["manifest"]]
        saved = np.load(args.pred_root / r["method"] / f"{r['run_id']}.npz")
        pred, rows = saved["pred"], saved["rows"]
        if not np.array_equal(rows, scopes.test_rows(r["manifest"], manifest)):
            problems.append(f"{tag}: saved rows are not the manifest's full test rows")
            continue
        ok = np.isfinite(pred)
        mae = float(np.abs(pred[ok] - cache.y[rows][ok]).mean()) if ok.any() else None
        if mae is None or not np.isclose(mae, r["check"]["mae_finite"], rtol=1e-9, atol=1e-12):
            problems.append(f"{tag}: MAE recheck {mae} != {r['check']['mae_finite']}")
        cal = _calibration_cells(r["method"])
        if cal and np.isfinite(pred[np.isin(cache.cells[rows], cal)]).any():
            problems.append(f"{tag}: calibration cells have saved predictions")
        masks = scopes.masks(r["manifest"], manifest, extended=True)
        for scope, m in r["scopes"].items():
            if m is None:
                continue
            mask = masks[scope]
            n_cells = len(np.unique(cache.cells[rows[mask]]))
            if m["micro"]["n"] != int(mask.sum()) or m["macro"]["n_groups"] != n_cells:
                problems.append(f"{tag} {scope}: n={m['micro']['n']}/{int(mask.sum())}, "
                                f"cells={m['macro']['n_groups']}/{n_cells}")
            elif not np.isclose(np.abs(pred[mask] - cache.y[rows[mask]]).mean(),
                                m["micro"]["MAE"], rtol=1e-9):
                problems.append(f"{tag} {scope}: micro MAE recheck differs")
        checked += 1
    return problems, checked, clipped


def merge_per_cell(records: list[dict], args) -> list[str]:
    """<out-root>/<method>/<experiment>_per_cell.csv from the per-run tables of recorded runs."""
    problems, groups = [], {}
    for r in records:
        groups.setdefault((r["method"], r["experiment"]), []).append(r["run_id"])
    for (method, experiment), run_ids in groups.items():
        frames = []
        for run_id in run_ids:
            path = args.pred_root / method / "per_cell" / f"{run_id}.csv"
            if path.exists():
                frames.append(pd.read_csv(path, keep_default_na=False))
            else:
                problems.append(f"{method} {run_id}: per-cell table missing")
        if frames:
            out = args.out_root / method / f"{experiment}_per_cell.csv"
            out.write_bytes(pd.concat(frames, ignore_index=True)
                            .to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return problems


def cmd_summary(args, cache: Cache | None) -> None:
    records = all_records(args.out_root)
    if not records:
        raise SystemExit("no M1 results found")
    problems, checked, clipped = audit_records(records, cache, args)
    problems += merge_per_cell(records, args)
    rows_frame = _rows_for_summary(records)
    table = summarize(rows_frame)
    eq_fold, eq_regime = summarize_e2_equal_valvt(rows_frame)
    write_json(args.out_root / "summary.json", {
        "problems": problems, "runs_rechecked": checked,
        "clipped_predictions": [list(c) for c in clipped],
        "table": json.loads(table.to_json(orient="records")),
        "table_e2_equal_valvt_per_fold": json.loads(eq_fold.to_json(orient="records")),
        "table_e2_equal_valvt": json.loads(eq_regime.to_json(orient="records"))})
    lines = ["# M1 baseline summary", "",
             "Generated by `scripts/plan_v4_m1.py summary`. MAE in ps; RE in %; "
             "E2/E3 values are means over the folds of each regime, then over seeds.",
             "E2 Ridge/LightGBM: seeds sharing a validation VT (11/37/71, 23/53) share one "
             "deterministic computation, so E2 has 2 distinct results per fold, not 5.",
             "Hence E2 `macro_MAE` above weights the two validation VTs 3:2, and `macro_MAE_sd` "
             "is the spread between those two results (the choice of validation VT), not "
             "seed variance; do not set it beside a seed SD. Equal-weight table at the end.",
             "`M1 SUMMARY PASS` covers M1-01..M1-04 only; M1 GO also needs M1-05 Ridge+.",
             "Tier 2 (optional until run): `ref_copy` (M1-06, k=1) and `ridge_plus_<A|B|C>` "
             "(M1-05, E2 only; C = main version, A/B = variant comparison). Both are scored on "
             "`primary`, `common_ratio_sensitivity` and Ridge+ also on `matched_all` (all cells, "
             "rows with a reference), never on `all`.", ""]
    cols = ["method", "experiment", "scope", "regime", "seeds", "folds", "macro_MAE",
            "macro_MAE_sd", "micro_MAE", "macro_P90RE_pct", "macro_P99RE_pct", "macro_R2"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for row in table[cols].itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v)
                                       for v in row) + " |")
    if len(eq_regime):
        lines += ["", "## E2 macro MAE, validation VTs weighted equally", "",
                  "| method | scope | regime | folds | macro_MAE_eq_valvt |", "|---|---|---|---|---|"]
        lines += [f"| {r.method} | {r.scope} | {r.regime} | {r.folds} | {r.macro_MAE_eq_valvt:.4f} |"
                  for r in eq_regime.itertuples(index=False)]
    lines += ["", f"Runs rechecked from saved predictions: {checked}",
              f"Runs/types with clipped predictions: {len(clipped)}", ""]
    lines += ["## GO checks", ""] + ([f"- FAIL: {p}" for p in problems] or ["- all PASS"])
    (args.out_root / "summary.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("\n".join(lines[-(len(problems) or 1) - 2:]))
    print("M1 SUMMARY " + ("FAIL" if problems else "PASS"))
    if problems:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("lut", "ridge", "lgbm", "ratio", "refcopy", "ridgeplus",
                                            "summary"))
    parser.add_argument("--exp", nargs="+", default=None, choices=("E1", "E2", "E3"),
                        help="default E1 E2 E3 (ridgeplus: E2 only)")
    parser.add_argument("--variant", nargs="+", default=[RIDGE_PLUS_MAIN],
                        choices=tuple(RIDGE_PLUS_VARIANTS),
                        help="ridgeplus: A residual only, B reference input only, C both "
                             "(default, main version); each goes to ridge_plus_<variant>/")
    parser.add_argument("--val-only", action="store_true",
                        help="ridgeplus: stage-1 validation-VT comparison only; no test rows, "
                             "no test metric, no result files besides one json")
    parser.add_argument("--open-test", action="store_true",
                        help="ridgeplus: score the held-out VT; only after the main version is "
                             "locked on --val-only (spec 5.1-7)")
    parser.add_argument("--val-out", type=Path, default=None,
                        help="ridgeplus --val-only output (default <out-root>/ridge_plus_val_only.json)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--types", nargs="+", default=None, help="smoke runs only")
    parser.add_argument("--threads", type=int, default=0, help="LightGBM threads (0 = all)")
    parser.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    parser.add_argument("--cache-stem", default=None)
    parser.add_argument("--out-root", type=Path, default=REPO / "experiments/plan_v4/m1")
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--no-recheck", action="store_true", help="summary without the cache")
    args = parser.parse_args()
    args.exp_given = args.exp
    if args.exp is None:
        args.exp = ["E1", "E2", "E3"]
    if args.val_only and args.command != "ridgeplus":
        raise SystemExit("--val-only is a ridgeplus option")
    if args.open_test and (args.command != "ridgeplus" or args.val_only):
        raise SystemExit("--open-test is a ridgeplus option and excludes --val-only")
    if args.pred_root is None:
        args.pred_root = args.cache_dir / "m1_preds" / args.out_root.name
    if bad := set(args.seeds) - set(SEEDS):
        raise SystemExit(f"seeds {sorted(bad)} are not in the locked SEEDS")
    t0 = time.perf_counter()
    if args.command == "summary":
        cmd_summary(args, None if args.no_recheck else Cache(args.cache_dir, args.cache_stem))
        return
    cache = Cache(args.cache_dir, args.cache_stem)
    scopes = Scopes(cache)
    {"lut": cmd_lut, "ridge": cmd_ridge, "lgbm": cmd_lgbm, "ratio": cmd_ratio,
     "refcopy": cmd_refcopy, "ridgeplus": cmd_ridgeplus}[args.command](args, cache, scopes)
    print(f"[done] {args.command} {time.perf_counter() - t0:.0f}s peak_rss={peak_memory_gb()}",
          flush=True)


def peak_memory_gb() -> str:
    """Peak resident memory of this process (needs psutil; Windows reports peak working set)."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "rss")
        return f"{peak / 2**30:.2f}GB"
    except ImportError:
        return "n/a (pip install psutil)"


if __name__ == "__main__":
    main()
