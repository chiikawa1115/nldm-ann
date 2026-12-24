"""PLAN v4 GPU-resident MLP trainer (L0/L1/L2) using conflict-free v4 feature cache."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO / "src")
_SCRIPTS_DIR = str(REPO / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from models.mlp_nldm import FeatureConditionedNldm
from plan_v4_baselines import apply_type_validation_floor
from plan_v4_data import TABLE_KEY
from plan_v4_metrics import NEAR_ZERO_PS, micro_macro_metrics_v4
from plan_v4_splits import resolve_split

TARGET_TRANSFORMS = ("zscore", "signed_log", "shifted_log")
TEST_PRED_FILE = "test_pred.npz"  # rows / y_true / pred_ps of the evaluated model (ps)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_commit(root: Path = REPO) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else None
    except OSError:
        return None


def resolve_cache_stem(manifest: dict[str, Any], cache_stem: str | None = None) -> str:
    """Resolve feature cache stem deterministically from dataset_sha256 + feature code hash."""
    if cache_stem:
        return cache_stem
    from plan_v4_w2 import FEATURE_CODE, code_hash

    dataset_sha = manifest.get("dataset_sha256")
    if not dataset_sha:
        ref = json.loads((REPO / "data/asap7_nldm.reference.json").read_text(encoding="utf-8"))
        dataset_sha = ref["parquet_sha256"]
    return f"features_{dataset_sha[:12]}_{code_hash(FEATURE_CODE)[:12]}"


def select_columns(
    groups: dict[str, list[str]],
    manifest: dict[str, Any],
    vt_onehot: bool = False,
) -> list[str]:
    """Select allowed feature columns for a PLAN v4 experiment manifest.

    Rules:
      - Common: base_other + arc + ordinal
      - E1, E3: + pin_cap_own, related_pin_cap_missing
      - E2, E4: + manifest["pin_cap_feature"] (if not None); never pin_cap_own or related_pin_cap_missing
      - Default excludes pvt and vt_onehot.
      - vt_onehot=True adds vt_onehot and removes vt_ordinal (mutually exclusive).
    """
    exp = manifest["experiment"]
    if exp not in ("E1", "E2", "E3", "E4"):
        raise ValueError(f"unsupported experiment: {exp}")

    cols: list[str] = []
    cols.extend(groups["base_other"])
    cols.extend(groups["arc"])
    cols.extend(groups["ordinal"])

    if exp in ("E1", "E3"):
        cols.extend(["pin_cap_own", "related_pin_cap_missing"])
    else:
        pin_cap_feat = manifest.get("pin_cap_feature")
        if pin_cap_feat is not None:
            cols.append(pin_cap_feat)

    if vt_onehot:
        cols = [c for c in cols if c != "vt_ordinal"]
        cols.extend(groups["vt_onehot"])

    # Safety assertions against leakage and invalid combinations
    pin_cap_group = set(groups.get("pin_cap", ()))
    vt_onehot_group = set(groups.get("vt_onehot", ()))
    pvt_group = set(groups.get("pvt", ()))
    col_set = set(cols)

    assert len(cols) == len(col_set), "duplicate columns selected"
    assert not (col_set & pvt_group), f"pvt columns must not be selected: {col_set & pvt_group}"
    if exp in ("E2", "E4"):
        assert "pin_cap_own" not in col_set, f"{exp} must not include pin_cap_own"
        assert "related_pin_cap_missing" not in col_set, f"{exp} must not include related_pin_cap_missing"
        if manifest.get("pin_cap_feature") is None:
            assert not (col_set & pin_cap_group), (
                f"{exp} with pin_cap_feature=None must not include any pin_cap column: "
                f"{col_set & pin_cap_group}"
            )
    if vt_onehot:
        assert "vt_ordinal" not in col_set, "vt_ordinal and vt_onehot must not coexist"
        assert vt_onehot_group.issubset(col_set), "vt_onehot columns missing"
    else:
        assert not (col_set & vt_onehot_group), "vt_onehot must not be selected by default"
        assert "vt_ordinal" in col_set, "vt_ordinal must be selected by default"

    return cols


@dataclass
class TargetTransform:
    kind: str
    mean: float
    std: float
    shift: float = 0.0

    @classmethod
    def fit(cls, y_train: np.ndarray, kind: str) -> "TargetTransform":
        if kind not in TARGET_TRANSFORMS:
            raise ValueError(f"unknown target transform: {kind}")
        y = np.asarray(y_train, dtype=np.float64)
        if y.size == 0:
            raise ValueError("cannot fit TargetTransform on empty array")
        shift = 0.0
        if kind == "zscore":
            u = y
        elif kind == "signed_log":
            u = np.sign(y) * np.log1p(np.abs(y))
        elif kind == "shifted_log":
            shift = float(max(0.0, 1.0 - float(np.min(y))))
            u = np.log(np.maximum(y + shift, 1e-6))
        else:  # pragma: no cover
            raise ValueError(kind)
        mean = float(np.mean(u))
        std = float(np.std(u))
        if std < 1e-12:
            std = 1.0
        return cls(kind=kind, mean=mean, std=std, shift=shift)

    def transform(self, y: np.ndarray) -> tuple[np.ndarray, int]:
        y64 = np.asarray(y, dtype=np.float64)
        n_clipped = 0
        if self.kind == "zscore":
            u = y64
        elif self.kind == "signed_log":
            u = np.sign(y64) * np.log1p(np.abs(y64))
        elif self.kind == "shifted_log":
            shifted = y64 + self.shift
            n_clipped = int(np.sum(shifted <= 0.0))
            u = np.log(np.maximum(shifted, 1e-6))
        else:  # pragma: no cover
            raise ValueError(self.kind)
        z = (u - self.mean) / self.std
        return z.astype(np.float32), n_clipped

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        z64 = np.asarray(z, dtype=np.float64)
        u = z64 * self.std + self.mean
        if self.kind == "zscore":
            return u
        if self.kind == "signed_log":
            return np.sign(u) * np.expm1(np.abs(u))
        if self.kind == "shifted_log":
            return np.exp(u) - self.shift
        raise ValueError(self.kind)  # pragma: no cover


def fit_feature_normalization(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std on train rows only; constant columns (std < 1e-12) get std = 1.0."""
    x64 = np.asarray(x_train, dtype=np.float64)
    mean = x64.mean(axis=0)
    std = x64.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def apply_feature_normalization(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float64) - mean) / std).astype(np.float32)


def negative_delay_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float | None]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true < 0.0
    n_neg = int(mask.sum())
    if n_neg == 0:
        return {"n_negative": 0, "negative_MAE": None}
    return {
        "n_negative": n_neg,
        "negative_MAE": float(np.abs(y_pred[mask] - y_true[mask]).mean()),
    }


def predict_tensor(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    """Run batched inference on a GPU/CPU tensor and return 1-D float64 numpy predictions."""
    model.eval()
    n = x_tensor.shape[0]
    preds = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            out = model(x_tensor[start:end]).squeeze(-1)
            preds[start:end] = out.detach().cpu().numpy().astype(np.float64)
    return preds


def _eval_mse(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    n = x_tensor.shape[0]
    if n == 0:
        return float("nan")
    total_sq = torch.zeros((), device=x_tensor.device, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            pred = model(x_tensor[start:end])
            diff = (pred - y_tensor[start:end]).to(torch.float64)
            total_sq += torch.sum(diff * diff)
    return float((total_sq / n).item())


def _train_epochs(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    micro_batch: int,
    epochs: int,
    x_val_t: torch.Tensor | None = None,
    y_val_t: torch.Tensor | None = None,
    patience: int | None = None,
) -> dict[str, Any]:
    """Mini-batch MSE training.

    With validation tensors: early stopping on validation MSE (keeps the best state).
    Without: exactly `epochs` epochs, no selection (E2 refit stage).
    """
    criterion = torch.nn.MSELoss()
    n_train = x_train_t.shape[0]
    use_val = x_val_t is not None
    best_val_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=x_train_t.device)
        for start in range(0, n_train, micro_batch):
            idx = perm[start : start + micro_batch]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_train_t[idx])
            loss = criterion(pred, y_train_t[idx])
            loss.backward()
            optimizer.step()
        epochs_run = epoch
        if not use_val:
            continue
        val_mse = _eval_mse(model, x_val_t, y_val_t, max(micro_batch, 16384))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve >= patience:
                break
    return {
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "best_state": best_state,
        "epochs_run": epochs_run,
    }


def _parse_types(raw_types: Sequence[str] | None) -> list[str] | None:
    if not raw_types:
        return None
    out: list[str] = []
    for item in raw_types:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _load_cache_index(index_path: Path, manifest: dict[str, Any]) -> pd.DataFrame:
    """Load only the index columns required for split resolution, filtering, and metrics."""
    available = set(pq.read_schema(index_path).names)
    if manifest.get("mode") == "leave_one_vt_out":
        cols = [c for c in ("cell_base", "vt_class", "topology_type") if c in available]
    else:
        cols = [
            c
            for c in dict.fromkeys([*TABLE_KEY, "slew", "load", "topology_type"])
            if c in available
        ]
    return pd.read_parquet(index_path, columns=cols)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class TrainContext:
    """Everything that depends only on (cache, manifest, seed), shared by the per-type runs."""

    manifest_bytes: bytes
    manifest: dict[str, Any]
    seed: int
    cache_dir: Path
    stem: str
    meta: dict[str, Any]
    index: pd.DataFrame  # cell_base, topology_type (+ vt_class for E2)
    labels: np.ndarray
    floored_types: list[str]
    x_mmap: np.ndarray
    y_mmap: np.ndarray


def load_context(
    cache_dir: Path, manifest_path: Path, seed: int, cache_stem: str | None = None
) -> TrainContext:
    """Read the cache index and resolve the split once for one (manifest, seed)."""
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    # E1 manifests fix the test points with their own `split_seed`; a different `--seed` would
    # draw the validation tables from another seed while keeping this seed's test points, so the
    # run would no longer be the one the manifest names (Fable review 2026-12-16).
    split_seed = manifest.get("split_seed")
    if split_seed is not None and int(split_seed) != int(seed):
        raise ValueError(
            f"--seed {seed} does not match manifest split_seed {split_seed} "
            f"({manifest_path.name}); use the seed the manifest was built for"
        )
    stem = resolve_cache_stem(manifest, cache_stem=cache_stem)
    meta = json.loads((cache_dir / f"{stem}.json").read_text(encoding="utf-8"))
    index = _load_cache_index(cache_dir / f"{stem}_index.parquet", manifest)
    x_mmap = np.load(cache_dir / f"{stem}.npy", mmap_mode="r")
    y_mmap = np.load(cache_dir / f"{stem}_target.npy", mmap_mode="r")

    # Split on the full index before type filtering so table/VT splits match manifests exactly
    labels = resolve_split(index, manifest, seed)
    is_e2 = manifest["experiment"] == "E2"
    floored_types: list[str] = []
    if not is_e2:  # E2 validation is a whole VT: every type has validation rows
        labels, floored_types = apply_type_validation_floor(index, labels, seed)
    index = index[["cell_base", "topology_type", *(["vt_class"] if is_e2 else [])]]
    return TrainContext(
        manifest_bytes=manifest_bytes, manifest=manifest, seed=int(seed),
        cache_dir=Path(cache_dir), stem=stem, meta=meta, index=index, labels=labels,
        floored_types=floored_types, x_mmap=x_mmap, y_mmap=y_mmap,
    )


def refit_epoch_count(selected_epochs: int, n_rows: int, micro_batch: int, min_updates: int) -> int:
    """E2 refit length: the epochs stage 1 selected, raised until the refit makes at least
    `min_updates` optimizer updates (EXPERIMENT_PLAN S16). `min_updates=0` means no floor."""
    updates_per_epoch = math.ceil(n_rows / micro_batch)
    return max(selected_epochs, math.ceil(min_updates / updates_per_epoch))


def run_training(
    *,
    cache_dir: Path,
    manifest_path: Path,
    seed: int,
    out_dir: Path,
    cache_stem: str | None = None,
    types: Sequence[str] | None = None,
    target_transform: str = "zscore",
    hidden_dims: Sequence[int] = (128, 128, 64),
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    micro_batch: int = 8192,
    epochs: int = 200,
    patience: int = 20,
    device_str: str = "cuda",
    select_best: str = "val",
    max_train_rows: int | None = None,
    vt_onehot: bool = False,
    no_test: bool = False,
    no_refit: bool = False,
    min_refit_updates: int = 0,
    context: TrainContext | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one MLP and evaluate it.

    Locked rules implemented here (EXPERIMENT_PLAN 共用規範):
      - 小 type 的 validation 保底 (E1/E3/E4): `apply_type_validation_floor`, the same function
        M1 uses, applied on the full index before type filtering.
      - E2 refit: stage 1 selects `best_epoch` on the validation VT; stage 2 retrains from the
        same seed on train + validation (all 3 training VTs) for exactly `best_epoch` epochs,
        refitting feature normalization and the target transform, and only that model is
        evaluated on test. Skipped when `no_test` (tuning only reads validation) or when
        `no_refit` (diagnostics only; not valid for reported E2 results).
      - Refit floor (S16, off by default): `min_refit_updates` raises the number of refit epochs
        when `best_epoch` gives fewer optimizer updates. Stage 1 is unaffected.

    `context` (from `load_context`) skips re-reading the index and re-resolving the split; it must
    belong to the same cache, manifest and seed. Results are identical with and without it.
    """
    t0 = time.perf_counter()
    seed_everything(seed)

    if context is None:
        context = load_context(cache_dir, manifest_path, seed, cache_stem=cache_stem)
    elif (
        context.manifest_bytes != manifest_path.read_bytes()
        or context.seed != int(seed)
        or context.cache_dir != Path(cache_dir)
        or (cache_stem is not None and context.stem != cache_stem)
    ):
        raise ValueError("context was loaded for another cache, manifest or seed")
    manifest_bytes, manifest, stem, meta = (
        context.manifest_bytes, context.manifest, context.stem, context.meta
    )
    index, labels, floored_types = context.index, context.labels, context.floored_types
    x_mmap, y_mmap = context.x_mmap, context.y_mmap

    selected_cols = select_columns(meta["groups"], manifest, vt_onehot=vt_onehot)
    col_to_idx = {name: i for i, name in enumerate(meta["columns"])}
    col_indices = np.array([col_to_idx[c] for c in selected_cols], dtype=np.int64)

    is_e2 = manifest["experiment"] == "E2"
    refit = is_e2 and not no_test and not no_refit
    parsed_types = _parse_types(types)
    if parsed_types is not None:
        unknown = sorted(set(parsed_types) - set(index["topology_type"].unique()))
        if unknown:
            raise ValueError(f"unknown topology types: {unknown}")
        type_mask = index["topology_type"].isin(parsed_types).to_numpy()
    else:
        type_mask = np.ones(len(index), dtype=bool)

    train_idx = np.flatnonzero((labels == "train") & type_mask)
    val_idx = np.flatnonzero((labels == "validation") & type_mask)
    test_idx = np.flatnonzero((labels == "test") & type_mask) if not no_test else np.empty(0, dtype=np.int64)
    del labels, type_mask
    gc.collect()

    if len(train_idx) == 0:
        raise ValueError("empty training partition after filtering")
    if len(val_idx) == 0:
        raise ValueError("empty validation partition after filtering")
    if not no_test and len(test_idx) == 0:
        raise ValueError("empty test partition after filtering (use --no-test to tune)")

    n_train_before_cap = int(len(train_idx))
    sampled_train_indices: list[int] | None = None
    if max_train_rows is not None and len(train_idx) > max_train_rows:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(train_idx), size=max_train_rows, replace=False))
        train_idx = train_idx[chosen]
        sampled_train_indices = train_idx.tolist()

    # Slice features and targets (copy only needed rows & columns into RAM)
    x_train_raw = np.asarray(x_mmap[train_idx][:, col_indices], dtype=np.float32)
    y_train_raw = np.asarray(y_mmap[train_idx], dtype=np.float64)
    x_val_raw = np.asarray(x_mmap[val_idx][:, col_indices], dtype=np.float32)
    y_val_raw = np.asarray(y_mmap[val_idx], dtype=np.float64)

    x_mean, x_std = fit_feature_normalization(x_train_raw)
    x_train_norm = apply_feature_normalization(x_train_raw, x_mean, x_std)
    x_val_norm = apply_feature_normalization(x_val_raw, x_mean, x_std)

    tf = TargetTransform.fit(y_train_raw, target_transform)
    y_train_norm, train_clipped = tf.transform(y_train_raw)
    y_val_norm, val_clipped = tf.transform(y_val_raw)

    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x_train_t = torch.from_numpy(x_train_norm).to(device)
    y_train_t = torch.from_numpy(y_train_norm).unsqueeze(-1).to(device)
    x_val_t = torch.from_numpy(x_val_norm).to(device)
    y_val_t = torch.from_numpy(y_val_norm).unsqueeze(-1).to(device)

    def _new_model() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        m = FeatureConditionedNldm(
            in_features=len(selected_cols),
            hidden_dims=tuple(hidden_dims),
            out_features=1,
        ).to(device)
        return m, torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)

    model, optimizer = _new_model()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_t0 = time.perf_counter()
    stage1 = _train_epochs(
        model, optimizer, x_train_t, y_train_t, micro_batch, epochs,
        x_val_t=x_val_t, y_val_t=y_val_t, patience=patience,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_elapsed = time.perf_counter() - train_t0
    best_val_mse = stage1["best_val_mse"]
    best_epoch = stage1["best_epoch"]
    epochs_run = stage1["epochs_run"]
    sec_per_epoch = train_elapsed / max(epochs_run, 1)

    if select_best == "val" and stage1["best_state"] is not None:
        model.load_state_dict(stage1["best_state"])

    # Stage-1 (selection) metrics: the model chosen on validation, before any refit.
    eval_batch = max(micro_batch, 16384)
    train_pred_z = predict_tensor(model, x_train_t, eval_batch)
    val_pred_z = predict_tensor(model, x_val_t, eval_batch)
    train_pred_ps = tf.inverse_transform(train_pred_z)
    val_pred_ps = tf.inverse_transform(val_pred_z)

    train_frame = pd.DataFrame(
        {
            "cell_base": index["cell_base"].iloc[train_idx].to_numpy(),
            "y_true": y_train_raw,
            "y_pred": train_pred_ps,
        }
    )
    val_frame = pd.DataFrame(
        {
            "cell_base": index["cell_base"].iloc[val_idx].to_numpy(),
            "y_true": y_val_raw,
            "y_pred": val_pred_ps,
        }
    )

    train_micro, train_macro, _ = micro_macro_metrics_v4(train_frame, floor_ps=NEAR_ZERO_PS)
    val_micro, val_macro, _ = micro_macro_metrics_v4(val_frame, floor_ps=NEAR_ZERO_PS)
    train_neg = negative_delay_stats(y_train_raw, train_pred_ps)
    val_neg = negative_delay_stats(y_val_raw, val_pred_ps)

    # E2 refit (EXPERIMENT_PLAN 共用規範「E2 refit」, locked 2026-12-05).
    refit_section: dict[str, Any] = {"enabled": bool(refit)}
    if refit:
        refit_epochs = best_epoch if select_best == "val" else epochs_run
        if refit_epochs < 1:
            raise ValueError("E2 refit: stage 1 selected no epoch (validation MSE never finite)")
        selected_epochs = refit_epochs
        refit_epochs = refit_epoch_count(
            selected_epochs, len(train_idx) + len(val_idx), micro_batch, min_refit_updates
        )
        del x_train_t, y_train_t, x_val_t, y_val_t, model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        x_refit_raw = np.concatenate([x_train_raw, x_val_raw])
        y_refit_raw = np.concatenate([y_train_raw, y_val_raw])
        x_mean, x_std = fit_feature_normalization(x_refit_raw)
        tf = TargetTransform.fit(y_refit_raw, target_transform)
        y_refit_norm, _ = tf.transform(y_refit_raw)
        x_refit_t = torch.from_numpy(
            apply_feature_normalization(x_refit_raw, x_mean, x_std)
        ).to(device)
        y_refit_t = torch.from_numpy(y_refit_norm).unsqueeze(-1).to(device)

        seed_everything(seed)  # same initial weights as stage 1, trained from scratch
        model, optimizer = _new_model()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        refit_t0 = time.perf_counter()
        _train_epochs(model, optimizer, x_refit_t, y_refit_t, micro_batch, refit_epochs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        refit_elapsed = time.perf_counter() - refit_t0

        refit_pred_ps = tf.inverse_transform(predict_tensor(model, x_refit_t, eval_batch))
        refit_frame = pd.DataFrame(
            {
                "cell_base": index["cell_base"].iloc[np.concatenate([train_idx, val_idx])].to_numpy(),
                "y_true": y_refit_raw,
                "y_pred": refit_pred_ps,
            }
        )
        refit_micro, refit_macro, _ = micro_macro_metrics_v4(refit_frame, floor_ps=NEAR_ZERO_PS)
        refit_section.update(
            {
                "epochs": int(refit_epochs),
                "floor_applied": bool(refit_epochs > selected_epochs),
                "n_rows": int(len(y_refit_raw)),
                "vt_classes": sorted(
                    index["vt_class"].iloc[np.concatenate([train_idx, val_idx])].unique().tolist()
                ),
                "train_seconds": round(refit_elapsed, 4),
                "fit": {"micro": refit_micro, "macro": refit_macro},
                "target_transform": asdict(tf),
            }
        )
        del x_refit_t, y_refit_t

    test_section: dict[str, Any] | None = None
    test_clipped = 0
    test_pred_payload: dict[str, np.ndarray] | None = None
    if not no_test and len(test_idx) > 0:
        x_test_raw = np.asarray(x_mmap[test_idx][:, col_indices], dtype=np.float32)
        y_test_raw = np.asarray(y_mmap[test_idx], dtype=np.float64)
        x_test_norm = apply_feature_normalization(x_test_raw, x_mean, x_std)
        _, test_clipped = tf.transform(y_test_raw)
        x_test_t = torch.from_numpy(x_test_norm).to(device)
        test_pred_z = predict_tensor(model, x_test_t, eval_batch)
        test_pred_ps = tf.inverse_transform(test_pred_z)
        test_frame = pd.DataFrame(
            {
                "cell_base": index["cell_base"].iloc[test_idx].to_numpy(),
                "y_true": y_test_raw,
                "y_pred": test_pred_ps,
            }
        )
        test_micro, test_macro, _ = micro_macro_metrics_v4(test_frame, floor_ps=NEAR_ZERO_PS)
        test_neg = negative_delay_stats(y_test_raw, test_pred_ps)
        test_section = {
            "micro": test_micro,
            "macro": test_macro,
            "negative": test_neg,
            "shifted_log_clipped_rows": test_clipped,
            "pred_file": TEST_PRED_FILE,
        }
        # Row positions are indices into the feature cache (same order as `_index.parquet`), so
        # per-type runs can be concatenated and re-scored with any scope (`primary`/`all`) and
        # with cell-level paired bootstrap, exactly like the M1 baselines.
        test_pred_payload = {
            "rows": test_idx.astype(np.int64),
            "y_true": y_test_raw,
            "pred_ps": test_pred_ps,
        }

    gpu_peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    total_elapsed = time.perf_counter() - t0

    metrics_payload: dict[str, Any] = {
        "train": {
            "micro": train_micro,
            "macro": train_macro,
            "negative": train_neg,
            "shifted_log_clipped_rows": train_clipped,
        },
        "validation": {
            "micro": val_micro,
            "macro": val_macro,
            "negative": val_neg,
            "shifted_log_clipped_rows": val_clipped,
        },
        "test": test_section,
        "refit": refit_section,
        "validation_floor_types": floored_types,
        "best_epoch": int(best_epoch),
        "best_val_mse_transformed": float(best_val_mse),
        "epochs_run": int(epochs_run),
        # True when stage 1 used its whole epoch budget without early stopping: the selected
        # `best_epoch` (and the E2 refit length derived from it) is then limited by the budget,
        # not by convergence. Such runs must not be reported as converged.
        "stage1_hit_epoch_cap": bool(epochs_run >= epochs),
        "train_seconds": round(train_elapsed, 4),
        "sec_per_epoch": round(sec_per_epoch, 6),
        "total_seconds": round(total_elapsed, 4),
        "gpu_peak_vram_bytes": gpu_peak_vram_bytes,
        "gpu_peak_vram_mib": round(gpu_peak_vram_bytes / (1024**2), 2),
        "n_train_rows": int(len(train_idx)),
        "n_train_rows_before_cap": n_train_before_cap,
        "n_val_rows": int(len(val_idx)),
        "n_test_rows": 0 if no_test else int(len(test_idx)),
    }

    config_payload: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "cache_stem": stem,
        "manifest": str(manifest_path),
        "experiment": manifest["experiment"],
        "mode": manifest["mode"],
        "seed": int(seed),
        "types": parsed_types,
        "target_transform": asdict(tf),
        "hidden_dims": list(hidden_dims),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "micro_batch": int(micro_batch),
        "epochs": int(epochs),
        "patience": int(patience),
        "device": str(device),
        "select_best": select_best,
        "max_train_rows": max_train_rows,
        "sampled_train_row_indices": sampled_train_indices,
        "vt_onehot": bool(vt_onehot),
        "no_test": bool(no_test),
        "no_refit": bool(no_refit),
        "min_refit_updates": int(min_refit_updates),
        "refit_train_plus_validation": bool(refit),
        "selected_columns": selected_cols,
        "n_features": len(selected_cols),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "git_commit": git_commit(),
        # Reproducibility: GPU runs are not bit-reproducible across hardware / torch builds.
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "torch_version": str(torch.__version__),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    if test_pred_payload is not None:
        np.savez_compressed(out_dir / TEST_PRED_FILE, **test_pred_payload)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "target_transform": asdict(tf),
            "selected_columns": selected_cols,
            "hidden_dims": list(hidden_dims),
            "refit_train_plus_validation": bool(refit),
            "epochs_trained": int(refit_section.get(
                "epochs", best_epoch if select_best == "val" else epochs_run
            )),
        },
        out_dir / "model.pt",
    )
    _write_json_atomic(out_dir / "metrics.json", metrics_payload)
    _write_json_atomic(out_dir / "config.json", config_payload)

    summary = (
        f"[DONE] types={parsed_types} tf={target_transform} seed={seed} "
        f"epochs={epochs_run} best_epoch={best_epoch} "
        f"refit={refit_section.get('epochs', 'off')} floored={len(floored_types)} "
        f"train_micro_R2={train_micro['R2']:.6f} train_micro_MAE={train_micro['MAE']:.4f} "
        f"val_macro_MAE={val_macro['MAE']:.4f} val_macro_P99RE={val_macro['P99RE_pct']:.2f}% "
        f"val_neg_MAE={val_neg['negative_MAE']} (n={val_neg['n_negative']}) "
        f"sec/ep={sec_per_epoch:.4f} vram={metrics_payload['gpu_peak_vram_mib']:.2f}MiB "
        f"total={total_elapsed:.2f}s"
    )
    print(summary, flush=True)
    if metrics_payload["stage1_hit_epoch_cap"]:
        print(
            f"[WARN] stage 1 used all {epochs} epochs without early stopping "
            f"(best_epoch={best_epoch}); not converged under this budget",
            file=sys.stderr,
            flush=True,
        )
    return metrics_payload, config_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PLAN v4 GPU-resident MLP trainer")
    p.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    p.add_argument("--cache-stem", type=str, default=None)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--types", nargs="+", default=None)
    p.add_argument("--target-transform", choices=TARGET_TRANSFORMS, default="zscore")
    p.add_argument("--hidden-dims", nargs="+", type=int, default=[128, 128, 64])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--micro-batch", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--select-best", choices=("val", "last"), default="val")
    p.add_argument("--max-train-rows", type=int, default=None)
    p.add_argument("--vt-onehot", action="store_true")
    p.add_argument("--no-test", action="store_true")
    p.add_argument(
        "--no-refit",
        action="store_true",
        help="E2 only: skip the locked train+validation refit (diagnostics; not for reported results)",
    )
    p.add_argument("--min-refit-updates", type=int, default=0,
                   help="E2 only: refit for at least this many optimizer updates (S16); 0 = off")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_training(
        cache_dir=args.cache_dir,
        manifest_path=args.manifest,
        seed=args.seed,
        out_dir=args.out,
        cache_stem=args.cache_stem,
        types=args.types,
        target_transform=args.target_transform,
        hidden_dims=args.hidden_dims,
        lr=args.lr,
        weight_decay=args.weight_decay,
        micro_batch=args.micro_batch,
        epochs=args.epochs,
        patience=args.patience,
        device_str=args.device,
        select_best=args.select_best,
        max_train_rows=args.max_train_rows,
        vt_onehot=args.vt_onehot,
        no_test=args.no_test,
        no_refit=args.no_refit,
        min_refit_updates=args.min_refit_updates,
    )


if __name__ == "__main__":
    main()
