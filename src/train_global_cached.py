"""Cached NLDM training and evaluation supporting gpu_resident, cpu_pinned, and mmap modes."""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from feature_cache import (
    DEFAULT_CACHE_DIR,
    FeatureCache,
    compute_partition_masks,
    fit_normalization_from_cache,
    load_feature_cache,
)
from global_engine import (
    NormalizationStats,
    file_sha256,
    seed_everything,
)
from metrics import micro_macro_metrics
from models.mlp_nldm import FeatureConditionedNldm

CACHE_MODES = ("gpu_resident", "cpu_pinned", "mmap")
SHUFFLE_MODES = ("chunked", "global")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except OSError:
        return None


def package_versions() -> dict[str, str | None]:
    names = ("torch", "numpy", "pandas", "pyarrow", "scipy")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _get_process_memory_bytes() -> tuple[int, int]:
    """Return (current_rss_bytes, peak_rss_bytes) using OS APIs without requiring psutil."""
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        scale = 1 if sys.platform == "darwin" else 1024
        rss = int(usage.ru_maxrss) * scale
        return rss, rss
    except Exception:
        return 0, 0


def _resolve_device(device_spec: str) -> torch.device:
    device_name = "cuda" if device_spec == "auto" and torch.cuda.is_available() else device_spec
    if device_name == "auto":
        device_name = "cpu"
    return torch.device(device_name)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _normalize_chunk(
    x_f32: np.ndarray,
    y_f32: np.ndarray,
    stats: NormalizationStats,
) -> tuple[np.ndarray, np.ndarray]:
    x_norm = ((x_f32.astype(np.float64) - stats.x_mean) / stats.x_std).astype(np.float32)
    y_norm = ((y_f32.astype(np.float64) - stats.y_mean) / stats.y_std).astype(np.float32)
    return x_norm, y_norm


def _compute_chunk_indices(
    mask: np.ndarray,
    chunk_lengths: np.ndarray,
    max_rows: int | None,
) -> tuple[list[tuple[int, int, np.ndarray]], int]:
    """Return per-chunk (src_start, src_end, local_indices) respecting max_rows."""
    slices: list[tuple[int, int, np.ndarray]] = []
    emitted = 0
    src_start = 0
    for clen in chunk_lengths.tolist():
        src_end = src_start + int(clen)
        chunk_mask = mask[src_start:src_end]
        local_idx = np.flatnonzero(chunk_mask)
        if max_rows is not None:
            remaining = max(0, max_rows - emitted)
            if remaining == 0:
                break
            local_idx = local_idx[:remaining]
        if len(local_idx) > 0:
            slices.append((src_start, src_end, local_idx))
            emitted += len(local_idx)
        src_start = src_end
        if max_rows is not None and emitted >= max_rows:
            break
    return slices, emitted


def _materialize_partition_tensors(
    cache: FeatureCache,
    chunk_slices: list[tuple[int, int, np.ndarray]],
    total_rows: int,
    stats: NormalizationStats,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Stream chunks into pre-allocated normalized CPU tensors, tracking chunk offsets."""
    x_out = torch.empty((total_rows, cache.n_features), dtype=torch.float32)
    y_out = torch.empty((total_rows, 1), dtype=torch.float32)
    chunk_ranges: list[tuple[int, int]] = []
    dst = 0
    for src_start, src_end, local_idx in chunk_slices:
        x_raw = np.asarray(cache.features_f32[src_start:src_end])[local_idx]
        y_raw = np.asarray(cache.value_f32[src_start:src_end])[local_idx]
        x_norm, y_norm = _normalize_chunk(x_raw, y_raw, stats)
        n = len(y_norm)
        x_out[dst : dst + n] = torch.from_numpy(x_norm)
        y_out[dst : dst + n, 0] = torch.from_numpy(y_norm)
        chunk_ranges.append((dst, dst + n))
        dst += n
    return x_out, y_out, chunk_ranges


def _evaluate_validation_tensor(
    model: FeatureConditionedNldm,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    eval_batch_size: int,
) -> float:
    n_val = len(y_val)
    if n_val == 0:
        return float("nan")
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, n_val, eval_batch_size):
            end = min(start + eval_batch_size, n_val)
            xb = x_val[start:end]
            yb = y_val[start:end]
            if xb.device != device:
                xb = xb.to(device)
                yb = yb.to(device)
            preds = model(xb)
            total_loss += torch.nn.functional.mse_loss(preds, yb, reduction="sum").to(torch.float64)
    return float(total_loss.item()) / float(n_val)


def _evaluate_validation_mmap(
    model: FeatureConditionedNldm,
    cache: FeatureCache,
    val_slices: list[tuple[int, int, np.ndarray]],
    stats: NormalizationStats,
    device: torch.device,
    eval_batch_size: int,
) -> float:
    if not val_slices:
        return float("nan")
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    with torch.no_grad():
        for src_start, src_end, local_idx in val_slices:
            x_raw = np.asarray(cache.features_f32[src_start:src_end])[local_idx]
            y_raw = np.asarray(cache.value_f32[src_start:src_end])[local_idx]
            x_norm, y_norm = _normalize_chunk(x_raw, y_raw, stats)
            x_chunk = torch.from_numpy(x_norm)
            y_chunk = torch.from_numpy(y_norm[:, None])
            n_chunk = len(y_chunk)
            for start in range(0, n_chunk, eval_batch_size):
                end = min(start + eval_batch_size, n_chunk)
                xb = x_chunk[start:end].to(device)
                yb = y_chunk[start:end].to(device)
                preds = model(xb)
                total_loss += torch.nn.functional.mse_loss(preds, yb, reduction="sum").to(torch.float64)
                count += end - start
    return float(total_loss.item()) / float(count) if count > 0 else float("nan")


def _evaluate_test_from_cache(
    model: FeatureConditionedNldm,
    best_state: dict[str, torch.Tensor],
    cache: FeatureCache,
    test_mask: np.ndarray,
    stats: NormalizationStats,
    contract: dict[str, Any],
    seed: int,
    checkpoint_path: Path,
    manifest_path: Path,
    eval_out: Path,
    device: torch.device,
    eval_batch_size: int,
    max_rows: int | None,
) -> dict[str, Any]:
    test_slices, n_test = _compute_chunk_indices(test_mask, cache.chunk_lengths_i64, max_rows)
    if n_test == 0 or not test_slices:
        raise RuntimeError("test partition is empty")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    vocab_arr = np.asarray(cache.cell_base_vocab, dtype=object)
    cell_bases_parts: list[np.ndarray] = []
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    with torch.no_grad():
        for src_start, src_end, local_idx in test_slices:
            x_raw = np.asarray(cache.features_f32[src_start:src_end])[local_idx]
            x_norm = ((x_raw.astype(np.float64) - stats.x_mean) / stats.x_std).astype(np.float32)
            x_chunk = torch.from_numpy(x_norm)
            n_chunk = len(x_chunk)
            preds_chunk = np.empty(n_chunk, dtype=np.float64)
            for start in range(0, n_chunk, eval_batch_size):
                end = min(start + eval_batch_size, n_chunk)
                xb = x_chunk[start:end].to(device)
                pred_norm = model(xb).cpu().numpy().ravel()
                preds_chunk[start:end] = pred_norm * stats.y_std + stats.y_mean

            cb_ids = np.asarray(cache.cell_base_id_u16[src_start:src_end])[local_idx]
            y_true_chunk = np.asarray(cache.value_f64[src_start:src_end])[local_idx].astype(float)
            cell_bases_parts.append(vocab_arr[cb_ids])
            y_true_parts.append(y_true_chunk)
            y_pred_parts.append(preds_chunk.astype(float))

    result = pd.DataFrame(
        {
            "cell_base": np.concatenate(cell_bases_parts),
            "y_true": np.concatenate(y_true_parts),
            "y_pred": np.concatenate(y_pred_parts),
        }
    )
    micro, macro, per_cell = micro_macro_metrics(result, group_col="cell_base")
    eval_out.mkdir(parents=True, exist_ok=True)
    per_cell.to_csv(eval_out / "per_cell_metrics.csv", index=False)
    summary = {
        "schema_version": 1,
        "mode": contract["mode"],
        "seed": int(seed),
        "micro": micro,
        "macro": macro,
        "heldout_pvt": contract.get("heldout_pvt"),
        "fold": contract.get("fold"),
        "n_negative_targets": int((result.y_true < 0).sum()),
        "checkpoint": str(checkpoint_path),
        "manifest": str(manifest_path),
    }
    _write_json_atomic(eval_out / "metrics.json", summary)
    return summary


def train_cached(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    manifest: Path | None = None,
    out: Path | None = None,
    parquet: Path | None = None,
    eval_out: Path | None = None,
    device: str = "auto",
    epochs: int = 50,
    patience: int = 8,
    micro_batch: int = 8192,
    eval_batch_size: int = 65536,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    hidden_dims: Sequence[int] = (128, 128, 64),
    seed: int | None = None,
    cache_mode: str = "gpu_resident",
    shuffle_mode: str = "chunked",
    use_value_f64_norm: bool = True,
    skip_dataset_hash: bool = False,
    verify_dataset_hash: bool = False,
    max_rows: int | None = None,
    validation_ratio: float = 0.1,
    save_last_checkpoint: bool = True,
) -> dict[str, Any]:
    """Train FeatureConditionedNldm using precomputed float32 feature cache."""
    if manifest is None:
        raise ValueError("manifest path is required")
    if out is None:
        raise ValueError("out path is required")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"unsupported cache_mode {cache_mode!r}; expected one of {CACHE_MODES}")
    if shuffle_mode not in SHUFFLE_MODES:
        raise ValueError(f"unsupported shuffle_mode {shuffle_mode!r}; expected one of {SHUFFLE_MODES}")
    if cache_mode == "mmap" and shuffle_mode == "global":
        raise ValueError("mmap cache_mode requires --shuffle-mode chunked")
    if epochs < 0:
        raise ValueError("epochs must be >= 0")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    if micro_batch < 1 or eval_batch_size < 1:
        raise ValueError("micro_batch and eval_batch_size must be >= 1")

    cache_dir = Path(cache_dir)
    manifest = Path(manifest)
    out = Path(out)
    eval_out = Path(eval_out) if eval_out is not None else None
    parquet = Path(parquet) if parquet is not None else None
    hidden_dims_list = [int(h) for h in hidden_dims]

    manifest_contract = json.loads(manifest.read_text(encoding="utf-8"))
    if manifest_contract.get("schema_version") != 1:
        raise ValueError("unsupported generalization manifest schema")
    manifest_sha = file_sha256(manifest)

    should_verify_parquet = bool(verify_dataset_hash or (not skip_dataset_hash and parquet is not None))
    if verify_dataset_hash and parquet is None:
        raise ValueError("parquet path is required when verify_dataset_hash=True")

    seed_val = int(
        seed if seed is not None else manifest_contract.get("split_seed", manifest_contract.get("fold", 0))
    )
    contract = {**manifest_contract, "_run_seed": seed_val}
    seed_everything(seed_val)
    torch_device = _resolve_device(device)

    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)

    t_run_start = time.perf_counter()
    cache: FeatureCache | None = None
    try:
        t_open_start = time.perf_counter()
        cache = load_feature_cache(
            cache_dir=cache_dir,
            parquet=parquet,
            verify_dataset_hash=should_verify_parquet,
            mmap_mode="r",
        )
        if manifest_contract.get("dataset_sha256") != cache.dataset_sha256:
            raise ValueError(
                f"manifest dataset_sha256 ({manifest_contract.get('dataset_sha256')}) "
                f"differs from cache ({cache.dataset_sha256})"
            )
        t_open_end = time.perf_counter()

        t_mask_start = time.perf_counter()
        masks = compute_partition_masks(cache, contract, validation_ratio=validation_ratio)
        fit_slices, n_fit = _compute_chunk_indices(masks["fit"], cache.chunk_lengths_i64, max_rows)
        val_slices, n_val = _compute_chunk_indices(masks["validation"], cache.chunk_lengths_i64, max_rows)
        n_test = int(masks["test"].sum()) if max_rows is None else min(int(masks["test"].sum()), max_rows)
        t_mask_end = time.perf_counter()

        t_norm_start = time.perf_counter()
        stats = fit_normalization_from_cache(
            cache,
            contract,
            max_rows=max_rows,
            validation_ratio=validation_ratio,
            use_value_f64=use_value_f64_norm,
        )
        t_norm_end = time.perf_counter()

        t_prep_tensor_start = time.perf_counter()
        x_fit: torch.Tensor | None = None
        y_fit: torch.Tensor | None = None
        x_val: torch.Tensor | None = None
        y_val: torch.Tensor | None = None
        fit_chunk_ranges: list[tuple[int, int]] = []

        if cache_mode in ("gpu_resident", "cpu_pinned"):
            x_fit_cpu, y_fit_cpu, fit_chunk_ranges = _materialize_partition_tensors(
                cache, fit_slices, n_fit, stats
            )
            x_val_cpu, y_val_cpu, _ = _materialize_partition_tensors(
                cache, val_slices, n_val, stats
            )
            if cache_mode == "gpu_resident":
                x_fit = x_fit_cpu.to(torch_device)
                y_fit = y_fit_cpu.to(torch_device)
                x_val = x_val_cpu.to(torch_device)
                y_val = y_val_cpu.to(torch_device)
                del x_fit_cpu, y_fit_cpu, x_val_cpu, y_val_cpu
            else:
                x_fit, y_fit, x_val, y_val = x_fit_cpu, y_fit_cpu, x_val_cpu, y_val_cpu

        pinned_ok = False
        x_stage_bufs: list[torch.Tensor] = []
        y_stage_bufs: list[torch.Tensor] = []
        stage_events: list[torch.cuda.Event | None] = [None, None]
        if cache_mode == "cpu_pinned":
            for _ in range(2):
                xb_s = torch.empty((micro_batch, cache.n_features), dtype=torch.float32)
                yb_s = torch.empty((micro_batch, 1), dtype=torch.float32)
                if torch_device.type == "cuda":
                    try:
                        xb_s = xb_s.pin_memory()
                        yb_s = yb_s.pin_memory()
                        pinned_ok = True
                    except RuntimeError:
                        pinned_ok = False
                x_stage_bufs.append(xb_s)
                y_stage_bufs.append(yb_s)

        model = FeatureConditionedNldm(
            len(stats.feature_names), tuple(hidden_dims_list), out_features=1
        ).to(torch_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        _sync_if_cuda(torch_device)
        t_prep_tensor_end = time.perf_counter()

        load_and_prep_seconds = t_prep_tensor_end - t_open_start
        prep_breakdown = {
            "cache_open_seconds": t_open_end - t_open_start,
            "partition_masks_seconds": t_mask_end - t_mask_start,
            "fit_normalization_seconds": t_norm_end - t_norm_start,
            "tensor_prep_and_upload_seconds": t_prep_tensor_end - t_prep_tensor_start,
            "cpu_pinned_host_memory_active": bool(pinned_ok) if cache_mode == "cpu_pinned" else None,
        }

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch: int | None = None
        stale = 0
        history: list[dict[str, Any]] = []
        epoch_timings: list[dict[str, Any]] = []
        last_path = out.with_suffix(".last.pt")

        for epoch in range(1, epochs + 1):
            _sync_if_cuda(torch_device)
            t_fit_start = time.perf_counter()
            model.train()
            fit_loss_sum = torch.zeros((), device=torch_device, dtype=torch.float64)
            fit_count = 0

            if cache_mode == "gpu_resident":
                assert x_fit is not None and y_fit is not None
                if shuffle_mode == "global":
                    order = torch.randperm(n_fit, device=torch_device)
                    for start_idx in range(0, n_fit, micro_batch):
                        idx = order[start_idx : start_idx + micro_batch]
                        xb = x_fit[idx]
                        yb = y_fit[idx]
                        optimizer.zero_grad(set_to_none=True)
                        loss = torch.nn.functional.mse_loss(model(xb), yb)
                        loss.backward()
                        optimizer.step()
                        n_b = len(yb)
                        fit_loss_sum += loss.detach().to(torch.float64) * n_b
                        fit_count += n_b
                else:
                    for c_start, c_end in fit_chunk_ranges:
                        chunk_len = c_end - c_start
                        if chunk_len <= 0:
                            continue
                        local_order = torch.randperm(chunk_len)
                        global_order = (local_order + c_start).to(torch_device)
                        for start_idx in range(0, chunk_len, micro_batch):
                            idx = global_order[start_idx : start_idx + micro_batch]
                            xb = x_fit[idx]
                            yb = y_fit[idx]
                            optimizer.zero_grad(set_to_none=True)
                            loss = torch.nn.functional.mse_loss(model(xb), yb)
                            loss.backward()
                            optimizer.step()
                            n_b = len(yb)
                            fit_loss_sum += loss.detach().to(torch.float64) * n_b
                            fit_count += n_b

            elif cache_mode == "cpu_pinned":
                assert x_fit is not None and y_fit is not None
                step_idx = 0

                def _run_cpu_pinned_order(order_cpu: torch.Tensor) -> None:
                    nonlocal fit_loss_sum, fit_count, step_idx
                    n_ord = len(order_cpu)
                    for start_idx in range(0, n_ord, micro_batch):
                        idx = order_cpu[start_idx : start_idx + micro_batch]
                        n_b = len(idx)
                        slot = step_idx & 1
                        if stage_events[slot] is not None:
                            stage_events[slot].synchronize()
                        x_dst = x_stage_bufs[slot][:n_b]
                        y_dst = y_stage_bufs[slot][:n_b]
                        torch.index_select(x_fit, 0, idx, out=x_dst)
                        torch.index_select(y_fit, 0, idx, out=y_dst)
                        xb = x_dst.to(torch_device, non_blocking=pinned_ok)
                        yb = y_dst.to(torch_device, non_blocking=pinned_ok)
                        if pinned_ok and torch_device.type == "cuda":
                            ev = torch.cuda.Event()
                            ev.record()
                            stage_events[slot] = ev
                        optimizer.zero_grad(set_to_none=True)
                        loss = torch.nn.functional.mse_loss(model(xb), yb)
                        loss.backward()
                        optimizer.step()
                        fit_loss_sum += loss.detach().to(torch.float64) * n_b
                        fit_count += n_b
                        step_idx += 1

                if shuffle_mode == "global":
                    _run_cpu_pinned_order(torch.randperm(n_fit))
                else:
                    for c_start, c_end in fit_chunk_ranges:
                        chunk_len = c_end - c_start
                        if chunk_len <= 0:
                            continue
                        _run_cpu_pinned_order(torch.randperm(chunk_len) + c_start)

                for slot in (0, 1):
                    if stage_events[slot] is not None:
                        stage_events[slot].synchronize()
                        stage_events[slot] = None

            else:  # mmap + chunked
                for src_start, src_end, local_idx in fit_slices:
                    x_raw = np.asarray(cache.features_f32[src_start:src_end])[local_idx]
                    y_raw = np.asarray(cache.value_f32[src_start:src_end])[local_idx]
                    x_norm, y_norm = _normalize_chunk(x_raw, y_raw, stats)
                    x_chunk = torch.from_numpy(x_norm)
                    y_chunk = torch.from_numpy(y_norm[:, None])
                    order = torch.randperm(len(x_chunk))
                    for start_idx in range(0, len(order), micro_batch):
                        idx = order[start_idx : start_idx + micro_batch]
                        xb = x_chunk[idx].to(torch_device)
                        yb = y_chunk[idx].to(torch_device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = torch.nn.functional.mse_loss(model(xb), yb)
                        loss.backward()
                        optimizer.step()
                        n_b = len(yb)
                        fit_loss_sum += loss.detach().to(torch.float64) * n_b
                        fit_count += n_b

            fit_mse = float(fit_loss_sum.item()) / float(fit_count) if fit_count > 0 else float("nan")
            _sync_if_cuda(torch_device)
            t_fit_end = time.perf_counter()

            t_val_start = time.perf_counter()
            if cache_mode in ("gpu_resident", "cpu_pinned"):
                assert x_val is not None and y_val is not None
                validation = _evaluate_validation_tensor(
                    model, x_val, y_val, torch_device, eval_batch_size
                )
            else:
                validation = _evaluate_validation_mmap(
                    model, cache, val_slices, stats, torch_device, eval_batch_size
                )
            _sync_if_cuda(torch_device)
            t_val_end = time.perf_counter()

            row = {
                "epoch": epoch,
                "fit_mse_norm": fit_mse,
                "validation_mse_norm": validation,
            }
            history.append(row)
            print(json.dumps(row), flush=True)

            t_ckpt_start = time.perf_counter()
            if np.isfinite(validation) and validation < best_loss:
                best_loss = validation
                best_epoch = epoch
                stale = 0
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            else:
                stale += 1

            out.parent.mkdir(parents=True, exist_ok=True)
            if save_last_checkpoint:
                torch.save(
                    {
                        "schema_version": 1,
                        "contract": manifest_contract,
                        "seed": seed_val,
                        "normalization": stats.to_dict(),
                        "hidden_dims": hidden_dims_list,
                        "last_model_state": {
                            key: value.detach().cpu() for key, value in model.state_dict().items()
                        },
                        "best_model_state": best_state,
                        "optimizer_state": optimizer.state_dict(),
                        "best_validation_mse_norm": best_loss,
                        "stale_epochs": stale,
                        "history": history,
                        "last_epoch": epoch,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": (
                            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                        ),
                    },
                    last_path,
                )
            t_ckpt_end = time.perf_counter()

            fit_s = t_fit_end - t_fit_start
            val_s = t_val_end - t_val_start
            ckpt_s = t_ckpt_end - t_ckpt_start
            epoch_total_s = fit_s + val_s + ckpt_s
            peak_vram = (
                int(torch.cuda.max_memory_allocated(torch_device))
                if torch_device.type == "cuda"
                else 0
            )
            _, peak_rss = _get_process_memory_bytes()
            epoch_timings.append(
                {
                    "epoch": epoch,
                    "fit_mse_norm": fit_mse,
                    "validation_mse_norm": validation,
                    "load_and_prep_seconds": load_and_prep_seconds if epoch == 1 else 0.0,
                    "fit_epoch_seconds": fit_s,
                    "val_epoch_seconds": val_s,
                    "checkpoint_seconds": ckpt_s,
                    "total_epoch_seconds": epoch_total_s,
                    "peak_vram_bytes": peak_vram,
                    "peak_rss_bytes": peak_rss,
                }
            )

            if stale >= patience:
                break

        if best_state is None:
            raise RuntimeError("validation partition produced no finite loss")

        t_final_ckpt_start = time.perf_counter()
        root = Path(__file__).resolve().parents[1]
        out.parent.mkdir(parents=True, exist_ok=True)
        runtime_seconds = time.perf_counter() - t_run_start
        checkpoint = {
            "schema_version": 1,
            "model_class": "FeatureConditionedNldm",
            "model_state": best_state,
            "hidden_dims": hidden_dims_list,
            "normalization": stats.to_dict(),
            "contract": manifest_contract,
            "manifest_path": str(manifest),
            "history": history,
            "best_validation_mse_norm": best_loss,
            "seed": seed_val,
            "runtime_seconds": runtime_seconds,
            "device": str(torch_device),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "package_versions": package_versions(),
            "cuda_runtime": torch.version.cuda,
            "gpu_name": (
                torch.cuda.get_device_name(torch_device) if torch_device.type == "cuda" else None
            ),
            "git_commit": git_commit(root),
            "max_rows": max_rows,
            "manifest_sha256": manifest_sha,
            "training_config": {
                "epochs": epochs,
                "patience": patience,
                "batch_rows": int(cache.batch_rows_built),
                "micro_batch": micro_batch,
                "eval_batch_size": eval_batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "hidden_dims": hidden_dims_list,
                "cache_mode": cache_mode,
                "shuffle_mode": shuffle_mode,
                "use_value_f64_norm": bool(use_value_f64_norm),
            },
        }
        torch.save(checkpoint, out)
        history_path = out.with_suffix(".history.json")
        _write_json_atomic(history_path, history)
        t_final_ckpt_end = time.perf_counter()

        eval_metrics: dict[str, Any] | None = None
        eval_seconds: float | None = None
        if eval_out is not None:
            del x_fit, y_fit, x_val, y_val
            if torch_device.type == "cuda":
                torch.cuda.empty_cache()
            _sync_if_cuda(torch_device)
            t_eval_start = time.perf_counter()
            eval_metrics = _evaluate_test_from_cache(
                model=model,
                best_state=best_state,
                cache=cache,
                test_mask=masks["test"],
                stats=stats,
                contract=manifest_contract,
                seed=seed_val,
                checkpoint_path=out,
                manifest_path=manifest,
                eval_out=eval_out,
                device=torch_device,
                eval_batch_size=eval_batch_size,
                max_rows=max_rows,
            )
            _sync_if_cuda(torch_device)
            eval_seconds = time.perf_counter() - t_eval_start

        total_wall_seconds = time.perf_counter() - t_run_start
        peak_vram_bytes = (
            int(torch.cuda.max_memory_allocated(torch_device))
            if torch_device.type == "cuda"
            else 0
        )
        peak_vram_reserved_bytes = (
            int(torch.cuda.max_memory_reserved(torch_device))
            if torch_device.type == "cuda"
            else 0
        )
        _, peak_rss_bytes = _get_process_memory_bytes()

        epoch_totals = [row["total_epoch_seconds"] for row in epoch_timings]
        steady_totals = epoch_totals[1:] if len(epoch_totals) > 1 else epoch_totals
        mean_epoch_s = float(np.mean(epoch_totals)) if epoch_totals else 0.0
        steady_epoch_s = float(np.mean(steady_totals)) if steady_totals else 0.0
        median_steady_s = float(np.median(steady_totals)) if steady_totals else 0.0

        timings_payload = {
            "schema_version": 1,
            "cache_dir": str(cache_dir),
            "manifest": str(manifest),
            "out": str(out),
            "cache_mode": cache_mode,
            "shuffle_mode": shuffle_mode,
            "device": str(torch_device),
            "gpu_name": (
                torch.cuda.get_device_name(torch_device) if torch_device.type == "cuda" else None
            ),
            "seed": seed_val,
            "use_value_f64_norm": bool(use_value_f64_norm),
            "n_fit": n_fit,
            "n_val": n_val,
            "n_test": n_test,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_mse_norm": float(best_loss),
            "load_and_prep_seconds": load_and_prep_seconds,
            "load_and_prep_breakdown": prep_breakdown,
            "final_checkpoint_save_seconds": t_final_ckpt_end - t_final_ckpt_start,
            "eval_seconds": eval_seconds,
            "total_train_seconds": runtime_seconds,
            "total_wall_seconds": total_wall_seconds,
            "mean_epoch_seconds": mean_epoch_s,
            "steady_state_epoch_seconds": steady_epoch_s,
            "median_steady_state_epoch_seconds": median_steady_s,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_reserved_bytes": peak_vram_reserved_bytes,
            "peak_rss_bytes": peak_rss_bytes,
            "epochs": epoch_timings,
        }
        timings_path = out.with_suffix(".timings.json")
        _write_json_atomic(timings_path, timings_payload)

        print(f"checkpoint={out} best_validation_mse_norm={best_loss:.8g}", flush=True)
        return {
            "checkpoint_path": str(out),
            "history_path": str(history_path),
            "timings_path": str(timings_path),
            "eval_out": str(eval_out) if eval_out is not None else None,
            "seed": seed_val,
            "cache_mode": cache_mode,
            "shuffle_mode": shuffle_mode,
            "device": str(torch_device),
            "n_fit": n_fit,
            "n_val": n_val,
            "n_test": n_test,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_mse_norm": float(best_loss),
            "normalization": stats.to_dict(),
            "history": history,
            "timings": timings_payload,
            "eval_metrics": eval_metrics,
        }
    finally:
        if cache is not None:
            cache.close()
        gc.collect()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train FeatureConditionedNldm from precomputed cache")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=65536)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[128, 128, 64])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-mode", choices=CACHE_MODES, default="gpu_resident")
    parser.add_argument("--shuffle-mode", choices=SHUFFLE_MODES, default="chunked")
    parser.add_argument(
        "--use-value-f64-norm",
        dest="use_value_f64_norm",
        action="store_true",
        default=True,
        help="Compute normalization target mean/std using cached float64 values (default)",
    )
    parser.add_argument(
        "--use-value-f32-norm",
        dest="use_value_f64_norm",
        action="store_false",
        help="Compute normalization target mean/std using cached float32 values",
    )
    parser.add_argument("--skip-dataset-hash", action="store_true")
    parser.add_argument("--verify-dataset-hash", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    train_cached(
        cache_dir=args.cache_dir,
        manifest=args.manifest,
        out=args.out,
        parquet=args.parquet,
        eval_out=args.eval_out,
        device=args.device,
        epochs=args.epochs,
        patience=args.patience,
        micro_batch=args.micro_batch,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dims=args.hidden_dims,
        seed=args.seed,
        cache_mode=args.cache_mode,
        shuffle_mode=args.shuffle_mode,
        use_value_f64_norm=args.use_value_f64_norm,
        skip_dataset_hash=args.skip_dataset_hash,
        verify_dataset_hash=args.verify_dataset_hash,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
