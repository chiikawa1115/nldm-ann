"""Consolidated CUDA microbenchmark, mode comparison, full parity run, and report generator."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from feature_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MANIFEST,
    DEFAULT_OUT_DIR,
    DEFAULT_PARQUET,
    DEFAULT_REF_METADATA,
)
from global_engine import NormalizationStats
from models.mlp_nldm import FeatureConditionedNldm
from train_global_cached import _resolve_device, _sync_if_cuda, train_cached

DEFAULT_BASELINE_RUN_DIR = Path(
    "experiments/asap7_generalization_v1/runs/unseen_cell_seed23_modelseed23"
)
DEFAULT_V0_REPRO_DIR = Path("experiments/seed23_diag_20261203/v0_repro_defaults")

BASELINE_TOTAL_SECONDS = 2874.0
BASELINE_EPOCHS = 12
BASELINE_EPOCH_SECONDS = BASELINE_TOTAL_SECONDS / BASELINE_EPOCHS  # 239.5 s
V0_REPRO_TOTAL_SECONDS = 2910.72
V0_REPRO_EPOCHS = 12
V0_REPRO_EPOCH_SECONDS = V0_REPRO_TOTAL_SECONDS / V0_REPRO_EPOCHS  # 242.56 s
BASELINE_THREE_VARIANT_HOURS = 9.0


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _rel_diff(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else abs(actual)
    return abs(actual - expected) / abs(expected)


def microbenchmark_gpu(
    device: torch.device,
    micro_batch: int = 8192,
    n_features: int = 42,
    n_fit_equiv: int = 9_248_611,
    n_steps_equiv: int = 1130,
    hidden_dims: tuple[int, ...] = (128, 128, 64),
) -> dict[str, Any]:
    """Measure isolated GPU compute, GPU randperm+gather, and H2D transfer costs."""
    if device.type != "cuda":
        return {
            "available": False,
            "device": str(device),
            "reason": "CUDA device not available for GPU kernel microbenchmark",
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    props = torch.cuda.get_device_properties(device)
    warmup_steps = 50
    bytes_per_step = (micro_batch * n_features + micro_batch) * 4
    total_bytes = bytes_per_step * n_steps_equiv

    # 1. Pure GPU forward + MSE + backward + AdamW step
    model = FeatureConditionedNldm(n_features, hidden_dims, out_features=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x_gpu = torch.randn((micro_batch, n_features), device=device, dtype=torch.float32)
    y_gpu = torch.randn((micro_batch, 1), device=device, dtype=torch.float32)

    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x_gpu), y_gpu)
        loss.backward()
        optimizer.step()
    _sync_if_cuda(device)

    t0 = time.perf_counter()
    for _ in range(n_steps_equiv):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x_gpu), y_gpu)
        loss.backward()
        optimizer.step()
    _sync_if_cuda(device)
    compute_only_s = time.perf_counter() - t0
    del x_gpu, y_gpu
    torch.cuda.empty_cache()

    # 2. GPU-resident randperm + gather overhead
    x_pool = torch.randn((n_fit_equiv, n_features), device=device, dtype=torch.float32)
    y_pool = torch.randn((n_fit_equiv, 1), device=device, dtype=torch.float32)
    try:
        for _ in range(2):
            perm_w = torch.randperm(n_fit_equiv, device=device)
            for s in range(0, min(n_fit_equiv, warmup_steps * micro_batch), micro_batch):
                idx = perm_w[s : s + micro_batch]
                _ = x_pool[idx]
                _ = y_pool[idx]
            del perm_w
        _sync_if_cuda(device)

        randperm_times: list[float] = []
        for _ in range(5):
            t_rp0 = time.perf_counter()
            perm_rp = torch.randperm(n_fit_equiv, device=device)
            _sync_if_cuda(device)
            randperm_times.append(time.perf_counter() - t_rp0)
            del perm_rp
        randperm_only_s = float(np.mean(randperm_times))

        t_rg0 = time.perf_counter()
        perm = torch.randperm(n_fit_equiv, device=device)
        for s in range(0, n_fit_equiv, micro_batch):
            idx = perm[s : s + micro_batch]
            xb = x_pool[idx]
            yb = y_pool[idx]
        _sync_if_cuda(device)
        randperm_and_gather_s = time.perf_counter() - t_rg0
        del perm, xb, yb

        # Full GPU-resident epoch equivalent (randperm + gather + compute)
        perm_w = torch.randperm(n_fit_equiv, device=device)
        for s in range(0, min(n_fit_equiv, warmup_steps * micro_batch), micro_batch):
            idx = perm_w[s : s + micro_batch]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x_pool[idx]), y_pool[idx])
            loss.backward()
            optimizer.step()
        del perm_w
        _sync_if_cuda(device)

        t_full0 = time.perf_counter()
        perm_f = torch.randperm(n_fit_equiv, device=device)
        for s in range(0, n_fit_equiv, micro_batch):
            idx = perm_f[s : s + micro_batch]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x_pool[idx]), y_pool[idx])
            loss.backward()
            optimizer.step()
        _sync_if_cuda(device)
        gpu_resident_epoch_step_s = time.perf_counter() - t_full0
        del perm_f
    finally:
        del x_pool, y_pool
        torch.cuda.empty_cache()

    # 3. H2D copy benchmarks (pageable vs pinned)
    x_page = torch.randn((micro_batch, n_features), dtype=torch.float32)
    y_page = torch.randn((micro_batch, 1), dtype=torch.float32)
    for _ in range(warmup_steps):
        _ = x_page.to(device)
        _ = y_page.to(device)
    _sync_if_cuda(device)

    t_h2d_p0 = time.perf_counter()
    for _ in range(n_steps_equiv):
        xg = x_page.to(device)
        yg = y_page.to(device)
    _sync_if_cuda(device)
    raw_pageable_h2d_s = time.perf_counter() - t_h2d_p0
    del xg, yg

    pinned_available = True
    raw_pinned_h2d_s: float | None = None
    cpu_index_select_pinned_h2d_s: float | None = None

    try:
        x_pin = x_page.pin_memory()
        y_pin = y_page.pin_memory()
        for _ in range(warmup_steps):
            _ = x_pin.to(device, non_blocking=True)
            _ = y_pin.to(device, non_blocking=True)
        _sync_if_cuda(device)

        t_h2d_pin0 = time.perf_counter()
        for _ in range(n_steps_equiv):
            xg = x_pin.to(device, non_blocking=True)
            yg = y_pin.to(device, non_blocking=True)
        _sync_if_cuda(device)
        raw_pinned_h2d_s = time.perf_counter() - t_h2d_pin0
        del xg, yg, x_pin, y_pin
    except RuntimeError:
        pinned_available = False

    # Realistic host random gather + H2D (250k host chunk)
    chunk_n = 250_000
    x_host_chunk = torch.randn((chunk_n, n_features), dtype=torch.float32)
    y_host_chunk = torch.randn((chunk_n, 1), dtype=torch.float32)
    idx_samples = [torch.randperm(chunk_n)[:micro_batch] for _ in range(16)]

    for i in range(warmup_steps):
        idx = idx_samples[i % len(idx_samples)]
        _ = x_host_chunk[idx].to(device)
        _ = y_host_chunk[idx].to(device)
    _sync_if_cuda(device)

    t_fancy0 = time.perf_counter()
    for i in range(n_steps_equiv):
        idx = idx_samples[i % len(idx_samples)]
        xg = x_host_chunk[idx].to(device)
        yg = y_host_chunk[idx].to(device)
    _sync_if_cuda(device)
    cpu_fancy_index_pageable_h2d_s = time.perf_counter() - t_fancy0
    del xg, yg

    if pinned_available:
        try:
            x_bufs = [torch.empty((micro_batch, n_features), dtype=torch.float32).pin_memory() for _ in range(2)]
            y_bufs = [torch.empty((micro_batch, 1), dtype=torch.float32).pin_memory() for _ in range(2)]
            events: list[torch.cuda.Event | None] = [None, None]
            for i in range(warmup_steps):
                slot = i & 1
                if events[slot] is not None:
                    events[slot].synchronize()
                idx = idx_samples[i % len(idx_samples)]
                torch.index_select(x_host_chunk, 0, idx, out=x_bufs[slot])
                torch.index_select(y_host_chunk, 0, idx, out=y_bufs[slot])
                _ = x_bufs[slot].to(device, non_blocking=True)
                _ = y_bufs[slot].to(device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                events[slot] = ev
            for ev in events:
                if ev is not None:
                    ev.synchronize()
            events = [None, None]

            t_sel0 = time.perf_counter()
            for i in range(n_steps_equiv):
                slot = i & 1
                if events[slot] is not None:
                    events[slot].synchronize()
                idx = idx_samples[i % len(idx_samples)]
                torch.index_select(x_host_chunk, 0, idx, out=x_bufs[slot])
                torch.index_select(y_host_chunk, 0, idx, out=y_bufs[slot])
                xg = x_bufs[slot].to(device, non_blocking=True)
                yg = y_bufs[slot].to(device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                events[slot] = ev
            for ev in events:
                if ev is not None:
                    ev.synchronize()
            _sync_if_cuda(device)
            cpu_index_select_pinned_h2d_s = time.perf_counter() - t_sel0
            del xg, yg, x_bufs, y_bufs
        except RuntimeError:
            pinned_available = False

    peak_vram = int(torch.cuda.max_memory_allocated(device))
    del model, optimizer, x_page, y_page, x_host_chunk, y_host_chunk
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "available": True,
        "measured_or_extrapolated": "measured",
        "device": str(device),
        "gpu_name": props.name,
        "total_vram_bytes": int(props.total_memory),
        "total_vram_gib": float(props.total_memory) / (1024.0**3),
        "micro_batch": micro_batch,
        "n_features": n_features,
        "n_fit_equiv": n_fit_equiv,
        "n_steps_equiv": n_steps_equiv,
        "bytes_transferred_per_epoch": total_bytes,
        "compute_only_seconds": compute_only_s,
        "compute_ms_per_step": 1000.0 * compute_only_s / n_steps_equiv,
        "gpu_randperm_only_seconds": randperm_only_s,
        "gpu_randperm_and_gather_seconds": randperm_and_gather_s,
        "gpu_gather_only_seconds": max(0.0, randperm_and_gather_s - randperm_only_s),
        "gpu_resident_epoch_step_seconds": gpu_resident_epoch_step_s,
        "pinned_memory_available": pinned_available,
        "raw_pageable_h2d_seconds": raw_pageable_h2d_s,
        "raw_pageable_h2d_gb_per_s": (total_bytes / 1e9) / raw_pageable_h2d_s if raw_pageable_h2d_s > 0 else None,
        "raw_pinned_h2d_seconds": raw_pinned_h2d_s,
        "raw_pinned_h2d_gb_per_s": (
            (total_bytes / 1e9) / raw_pinned_h2d_s
            if raw_pinned_h2d_s and raw_pinned_h2d_s > 0
            else None
        ),
        "cpu_fancy_index_pageable_h2d_seconds": cpu_fancy_index_pageable_h2d_s,
        "cpu_index_select_pinned_h2d_seconds": cpu_index_select_pinned_h2d_s,
        "microbenchmark_peak_vram_bytes": peak_vram,
    }


def _summarize_mode_run(res: dict[str, Any]) -> dict[str, Any]:
    t = res["timings"]
    steady_s = float(t["steady_state_epoch_seconds"])
    mean_s = float(t["mean_epoch_seconds"])
    peak_vram = int(t["peak_vram_bytes"])
    peak_rss = int(t["peak_rss_bytes"])
    return {
        "cache_mode": res["cache_mode"],
        "shuffle_mode": res["shuffle_mode"],
        "device": res["device"],
        "completed_epochs": res["completed_epochs"],
        "load_and_prep_seconds": float(t["load_and_prep_seconds"]),
        "load_and_prep_breakdown": t["load_and_prep_breakdown"],
        "epoch_1_seconds": float(t["epochs"][0]["total_epoch_seconds"]) if t["epochs"] else None,
        "mean_epoch_seconds": mean_s,
        "steady_state_epoch_seconds": steady_s,
        "median_steady_state_epoch_seconds": float(t["median_steady_state_epoch_seconds"]),
        "total_wall_seconds": float(t["total_wall_seconds"]),
        "peak_vram_bytes": peak_vram,
        "peak_vram_gib": float(peak_vram) / (1024.0**3),
        "peak_rss_bytes": peak_rss,
        "peak_rss_gib": float(peak_rss) / (1024.0**3),
        "speedup_vs_baseline_epoch_239_5s": BASELINE_EPOCH_SECONDS / steady_s if steady_s > 0 else None,
        "speedup_vs_v0_repro_epoch_242_56s": V0_REPRO_EPOCH_SECONDS / steady_s if steady_s > 0 else None,
        "epochs": t["epochs"],
    }


def _compare_metric_dicts(actual: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, base_val in baseline.items():
        if key not in actual:
            continue
        act_val = actual[key]
        if isinstance(base_val, (int, float)) and isinstance(act_val, (int, float)):
            if key in ("n", "n_groups"):
                out[key] = {
                    "actual": int(act_val),
                    "baseline": int(base_val),
                    "exact_match": int(act_val) == int(base_val),
                }
            else:
                out[key] = {
                    "actual": float(act_val),
                    "baseline": float(base_val),
                    "abs_diff": abs(float(act_val) - float(base_val)),
                    "rel_diff": _rel_diff(float(act_val), float(base_val)),
                }
    return out


def _compare_normalization(actual_dict: dict[str, Any], baseline_dict: dict[str, Any]) -> dict[str, Any]:
    act = NormalizationStats.from_dict(actual_dict)
    base = NormalizationStats.from_dict(baseline_dict)
    x_mean_abs = np.abs(act.x_mean - base.x_mean)
    x_mean_rel = np.array([_rel_diff(a, b) for a, b in zip(act.x_mean, base.x_mean)])
    x_std_abs = np.abs(act.x_std - base.x_std)
    x_std_rel = np.array([_rel_diff(a, b) for a, b in zip(act.x_std, base.x_std)])
    return {
        "feature_names_match": act.feature_names == base.feature_names,
        "n_fit_actual": int(act.n_fit),
        "n_fit_baseline": int(base.n_fit),
        "n_fit_match": int(act.n_fit) == int(base.n_fit),
        "x_mean_max_abs_diff": float(x_mean_abs.max()),
        "x_mean_max_rel_diff": float(x_mean_rel.max()),
        "x_std_max_abs_diff": float(x_std_abs.max()),
        "x_std_max_rel_diff": float(x_std_rel.max()),
        "y_mean_actual": float(act.y_mean),
        "y_mean_baseline": float(base.y_mean),
        "y_mean_abs_diff": float(abs(act.y_mean - base.y_mean)),
        "y_mean_rel_diff": _rel_diff(act.y_mean, base.y_mean),
        "y_std_actual": float(act.y_std),
        "y_std_baseline": float(base.y_std),
        "y_std_abs_diff": float(abs(act.y_std - base.y_std)),
        "y_std_rel_diff": _rel_diff(act.y_std, base.y_std),
    }


def run_benchmark(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    parquet: Path = DEFAULT_PARQUET,
    manifest: Path = DEFAULT_MANIFEST,
    baseline_run_dir: Path = DEFAULT_BASELINE_RUN_DIR,
    baseline_metadata: Path = DEFAULT_REF_METADATA,
    out_dir: Path = DEFAULT_OUT_DIR,
    v0_repro_dir: Path = DEFAULT_V0_REPRO_DIR,
    device: str = "auto",
    seed: int = 23,
    micro_batch: int = 8192,
    eval_batch_size: int = 65536,
    mode_compare_epochs: int = 3,
    full_epochs: int = 50,
    patience: int = 8,
    skip_dataset_hash: bool = False,
    skip_evaluate_global: bool = False,
) -> dict[str, Any]:
    """Run microbenchmark, 3-epoch mode comparison, full parity/global runs, and write reports."""
    root = Path(__file__).resolve().parents[1]
    cache_dir = Path(cache_dir)
    parquet = Path(parquet)
    manifest = Path(manifest)
    baseline_run_dir = Path(baseline_run_dir)
    baseline_metadata = Path(baseline_metadata)
    out_dir = Path(out_dir)
    v0_repro_dir = Path(v0_repro_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    torch_device = _resolve_device(device)
    device_str = str(torch_device)

    # 1. Pure GPU kernel microbenchmark
    micro_res = microbenchmark_gpu(torch_device, micro_batch=micro_batch)

    # 2. Mode comparison (3 epochs each)
    mode_configs = [
        ("gpu_resident", "global"),
        ("gpu_resident", "chunked"),
        ("cpu_pinned", "chunked"),
        ("mmap", "chunked"),
    ]
    mode_comparison: dict[str, Any] = {}
    for cache_mode, shuffle_mode in mode_configs:
        gc.collect()
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()
        run_name = f"cmp_{cache_mode}_{shuffle_mode}"
        res = train_cached(
            cache_dir=cache_dir,
            manifest=manifest,
            out=runs_dir / run_name / "model.pt",
            parquet=parquet if not skip_dataset_hash else None,
            eval_out=None,
            device=device_str,
            epochs=mode_compare_epochs,
            patience=patience,
            micro_batch=micro_batch,
            eval_batch_size=eval_batch_size,
            seed=seed,
            cache_mode=cache_mode,
            shuffle_mode=shuffle_mode,
            skip_dataset_hash=skip_dataset_hash,
        )
        mode_comparison[f"{cache_mode}__{shuffle_mode}"] = _summarize_mode_run(res)

    # 3. Full parity run (gpu_resident + chunked)
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
    chunked_dir = runs_dir / "parity_gpu_resident_chunked"
    chunked_ckpt = chunked_dir / "model.pt"
    chunked_eval_dir = chunked_dir / "evaluation_cached"
    full_chunked = train_cached(
        cache_dir=cache_dir,
        manifest=manifest,
        out=chunked_ckpt,
        parquet=parquet if not skip_dataset_hash else None,
        eval_out=chunked_eval_dir,
        device=device_str,
        epochs=full_epochs,
        patience=patience,
        micro_batch=micro_batch,
        eval_batch_size=eval_batch_size,
        seed=seed,
        cache_mode="gpu_resident",
        shuffle_mode="chunked",
        skip_dataset_hash=skip_dataset_hash,
    )

    # Direct evaluate_global.py compatibility check on the chunked checkpoint
    eval_global_dir = chunked_dir / "evaluation_global"
    eval_global_summary: dict[str, Any] = {"executed": False}
    eval_global_metrics: dict[str, Any] | None = None
    if not skip_evaluate_global:
        cmd = [
            sys.executable,
            str(root / "src" / "evaluate_global.py"),
            "--parquet",
            str(parquet),
            "--manifest",
            str(manifest),
            "--checkpoint",
            str(chunked_ckpt),
            "--out",
            str(eval_global_dir),
            "--device",
            device_str,
            "--batch-rows",
            "250000",
        ]
        if skip_dataset_hash:
            cmd.append("--skip-dataset-hash")
        t_eg0 = time.perf_counter()
        subprocess.run(cmd, cwd=root, check=True)
        eval_global_seconds = time.perf_counter() - t_eg0
        eval_global_metrics = json.loads((eval_global_dir / "metrics.json").read_text(encoding="utf-8"))
        cached_pc = pd.read_csv(chunked_eval_dir / "per_cell_metrics.csv").sort_values("cell_base").reset_index(drop=True)
        global_pc = pd.read_csv(eval_global_dir / "per_cell_metrics.csv").sort_values("cell_base").reset_index(drop=True)
        max_cell_mae_diff = float(np.abs(cached_pc["MAE"].to_numpy() - global_pc["MAE"].to_numpy()).max())
        eval_global_summary = {
            "executed": True,
            "runtime_seconds": eval_global_seconds,
            "cached_eval_seconds": full_chunked["timings"]["eval_seconds"],
            "eval_speedup_cached_vs_evaluate_global": (
                eval_global_seconds / full_chunked["timings"]["eval_seconds"]
                if full_chunked["timings"]["eval_seconds"]
                else None
            ),
            "micro_comparison": _compare_metric_dicts(
                full_chunked["eval_metrics"]["micro"], eval_global_metrics["micro"]
            ),
            "macro_comparison": _compare_metric_dicts(
                full_chunked["eval_metrics"]["macro"], eval_global_metrics["macro"]
            ),
            "per_cell_mae_max_abs_diff": max_cell_mae_diff,
            "n_negative_targets_match": (
                full_chunked["eval_metrics"]["n_negative_targets"]
                == eval_global_metrics["n_negative_targets"]
            ),
        }

    # 4. Full gpu_resident + global run
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
    global_dir = runs_dir / "full_gpu_resident_global"
    full_global = train_cached(
        cache_dir=cache_dir,
        manifest=manifest,
        out=global_dir / "model.pt",
        parquet=parquet if not skip_dataset_hash else None,
        eval_out=global_dir / "evaluation_cached",
        device=device_str,
        epochs=full_epochs,
        patience=patience,
        micro_batch=micro_batch,
        eval_batch_size=eval_batch_size,
        seed=seed,
        cache_mode="gpu_resident",
        shuffle_mode="global",
        skip_dataset_hash=skip_dataset_hash,
    )

    def _full_run_perf(res: dict[str, Any]) -> dict[str, Any]:
        t = res["timings"]
        steady_s = float(t["steady_state_epoch_seconds"])
        mean_s = float(t["mean_epoch_seconds"])
        train_s = float(t["total_train_seconds"])
        wall_s = float(t["total_wall_seconds"])
        return {
            "cache_mode": res["cache_mode"],
            "shuffle_mode": res["shuffle_mode"],
            "completed_epochs": res["completed_epochs"],
            "best_epoch": res["best_epoch"],
            "best_validation_mse_norm": float(res["best_validation_mse_norm"]),
            "load_and_prep_seconds": float(t["load_and_prep_seconds"]),
            "load_and_prep_breakdown": t["load_and_prep_breakdown"],
            "mean_epoch_seconds": mean_s,
            "steady_state_epoch_seconds": steady_s,
            "median_steady_state_epoch_seconds": float(t["median_steady_state_epoch_seconds"]),
            "total_train_seconds": train_s,
            "eval_seconds": t["eval_seconds"],
            "total_wall_seconds": wall_s,
            "peak_vram_bytes": int(t["peak_vram_bytes"]),
            "peak_vram_gib": float(t["peak_vram_bytes"]) / (1024.0**3),
            "peak_rss_bytes": int(t["peak_rss_bytes"]),
            "peak_rss_gib": float(t["peak_rss_bytes"]) / (1024.0**3),
            "epoch_speedup_vs_239_5s": BASELINE_EPOCH_SECONDS / steady_s if steady_s > 0 else None,
            "epoch_speedup_vs_242_56s": V0_REPRO_EPOCH_SECONDS / steady_s if steady_s > 0 else None,
            "train_wall_speedup_vs_2874s": BASELINE_TOTAL_SECONDS / train_s if train_s > 0 else None,
            "epochs": t["epochs"],
        }

    chunked_perf = _full_run_perf(full_chunked)
    global_perf = _full_run_perf(full_global)

    # Extrapolations (strictly separated from measured results)
    chunked_steady_s = chunked_perf["steady_state_epoch_seconds"]
    global_steady_s = global_perf["steady_state_epoch_seconds"]
    chunked_speedup = chunked_perf["epoch_speedup_vs_239_5s"] or 1.0
    global_speedup = global_perf["epoch_speedup_vs_239_5s"] or 1.0

    extrapolated = {
        "measured_or_extrapolated": "extrapolated",
        "baseline_assumptions": {
            "baseline_3_variant_seed23_hours": BASELINE_THREE_VARIANT_HOURS,
            "baseline_3_variant_seed23_seconds": BASELINE_THREE_VARIANT_HOURS * 3600.0,
            "baseline_epoch_seconds": BASELINE_EPOCH_SECONDS,
            "note": (
                "Proportional scaling assumes identical epoch counts and excludes one-time cache build cost; "
                "3x single-run wall time assumes 3 variants have comparable epoch counts to unseen_cell_seed23."
            ),
        },
        "chunked_gpu_resident_projection": {
            "epoch_speedup_used": chunked_speedup,
            "scaled_from_9h_seconds": (BASELINE_THREE_VARIANT_HOURS * 3600.0) / chunked_speedup,
            "scaled_from_9h_minutes": ((BASELINE_THREE_VARIANT_HOURS * 3600.0) / chunked_speedup) / 60.0,
            "three_times_measured_full_wall_seconds": 3.0 * chunked_perf["total_wall_seconds"],
            "three_times_measured_full_wall_minutes": (3.0 * chunked_perf["total_wall_seconds"]) / 60.0,
            "per_epoch_within_6_to_12s": 6.0 <= chunked_steady_s <= 12.0,
            "speedup_within_20_to_40x": 20.0 <= chunked_speedup <= 40.0,
        },
        "global_gpu_resident_projection": {
            "epoch_speedup_used": global_speedup,
            "scaled_from_9h_seconds": (BASELINE_THREE_VARIANT_HOURS * 3600.0) / global_speedup,
            "scaled_from_9h_minutes": ((BASELINE_THREE_VARIANT_HOURS * 3600.0) / global_speedup) / 60.0,
            "three_times_measured_full_wall_seconds": 3.0 * global_perf["total_wall_seconds"],
            "three_times_measured_full_wall_minutes": (3.0 * global_perf["total_wall_seconds"]) / 60.0,
            "per_epoch_within_6_to_12s": 6.0 <= global_steady_s <= 12.0,
            "speedup_within_20_to_40x": 20.0 <= global_speedup <= 40.0,
        },
    }

    gpu_benchmark_payload = {
        "schema_version": 1,
        "measured_or_extrapolated": "measured_and_extrapolated_explicitly_separated",
        "manifest": str(manifest),
        "cache_dir": str(cache_dir),
        "seed": seed,
        "baselines": {
            "unseen_cell_seed23_modelseed23": {
                "total_seconds": BASELINE_TOTAL_SECONDS,
                "epochs": BASELINE_EPOCHS,
                "seconds_per_epoch": BASELINE_EPOCH_SECONDS,
            },
            "v0_repro_defaults": {
                "total_seconds": V0_REPRO_TOTAL_SECONDS,
                "epochs": V0_REPRO_EPOCHS,
                "seconds_per_epoch": V0_REPRO_EPOCH_SECONDS,
            },
        },
        "measured": {
            "measured_or_extrapolated": "measured",
            "gpu_kernel_microbenchmark": micro_res,
            "mode_comparison": mode_comparison,
            "full_runs": {
                "parity_gpu_resident_chunked": chunked_perf,
                "full_gpu_resident_global": global_perf,
            },
            "evaluate_global_compat": eval_global_summary,
        },
        "extrapolated": extrapolated,
    }
    _write_json_atomic(out_dir / "gpu_benchmark.json", gpu_benchmark_payload)

    # Parity report
    baseline_metrics = (
        json.loads((baseline_run_dir / "evaluation" / "metrics.json").read_text(encoding="utf-8"))
        if (baseline_run_dir / "evaluation" / "metrics.json").exists()
        else None
    )
    baseline_history = (
        json.loads((baseline_run_dir / "model.history.json").read_text(encoding="utf-8"))
        if (baseline_run_dir / "model.history.json").exists()
        else None
    )
    baseline_meta_payload = (
        json.loads(baseline_metadata.read_text(encoding="utf-8"))
        if baseline_metadata.exists()
        else None
    )
    v0_history = (
        json.loads((v0_repro_dir / "model.history.json").read_text(encoding="utf-8"))
        if (v0_repro_dir / "model.history.json").exists()
        else None
    )

    norm_parity = (
        _compare_normalization(full_chunked["normalization"], baseline_meta_payload["normalization"])
        if baseline_meta_payload is not None and "normalization" in baseline_meta_payload
        else {"available": False}
    )

    history_parity: dict[str, Any] = {"available": baseline_history is not None}
    if baseline_history is not None:
        base_best_row = min(baseline_history, key=lambda r: r["validation_mse_norm"])
        overlap = min(len(baseline_history), len(full_chunked["history"]))
        epoch_diffs = []
        for idx in range(overlap):
            b_row = baseline_history[idx]
            c_row = full_chunked["history"][idx]
            epoch_diffs.append(
                {
                    "epoch": int(c_row["epoch"]),
                    "baseline_fit_mse_norm": float(b_row["fit_mse_norm"]),
                    "cached_fit_mse_norm": float(c_row["fit_mse_norm"]),
                    "fit_abs_diff": abs(float(c_row["fit_mse_norm"]) - float(b_row["fit_mse_norm"])),
                    "baseline_val_mse_norm": float(b_row["validation_mse_norm"]),
                    "cached_val_mse_norm": float(c_row["validation_mse_norm"]),
                    "val_abs_diff": abs(
                        float(c_row["validation_mse_norm"]) - float(b_row["validation_mse_norm"])
                    ),
                }
            )
        history_parity = {
            "available": True,
            "baseline_completed_epochs": len(baseline_history),
            "baseline_best_epoch": int(base_best_row["epoch"]),
            "baseline_best_validation_mse_norm": float(base_best_row["validation_mse_norm"]),
            "cached_chunked_completed_epochs": full_chunked["completed_epochs"],
            "cached_chunked_best_epoch": full_chunked["best_epoch"],
            "cached_chunked_best_validation_mse_norm": float(full_chunked["best_validation_mse_norm"]),
            "cached_global_completed_epochs": full_global["completed_epochs"],
            "cached_global_best_epoch": full_global["best_epoch"],
            "cached_global_best_validation_mse_norm": float(full_global["best_validation_mse_norm"]),
            "v0_repro_best_validation_mse_norm": (
                float(min(v0_history, key=lambda r: r["validation_mse_norm"])["validation_mse_norm"])
                if v0_history
                else None
            ),
            "overlapping_epochs": epoch_diffs,
        }

    eval_parity: dict[str, Any] = {"available": baseline_metrics is not None}
    if baseline_metrics is not None:
        eval_parity = {
            "available": True,
            "baseline_metrics": baseline_metrics,
            "cached_chunked_metrics": full_chunked["eval_metrics"],
            "cached_global_metrics": full_global["eval_metrics"],
            "cached_chunked_vs_baseline": {
                "micro": _compare_metric_dicts(
                    full_chunked["eval_metrics"]["micro"], baseline_metrics["micro"]
                ),
                "macro": _compare_metric_dicts(
                    full_chunked["eval_metrics"]["macro"], baseline_metrics["macro"]
                ),
            },
            "cached_global_vs_baseline": {
                "micro": _compare_metric_dicts(
                    full_global["eval_metrics"]["micro"], baseline_metrics["micro"]
                ),
                "macro": _compare_metric_dicts(
                    full_global["eval_metrics"]["macro"], baseline_metrics["macro"]
                ),
            },
            "cached_eval_vs_evaluate_global": eval_global_summary,
        }

    parity_report_payload = {
        "schema_version": 1,
        "manifest": str(manifest),
        "seed": seed,
        "partition_counts": {
            "n_fit": full_chunked["n_fit"],
            "n_val": full_chunked["n_val"],
            "n_test": full_chunked["n_test"],
        },
        "normalization_parity": norm_parity,
        "training_convergence_parity": history_parity,
        "test_evaluation_parity": eval_parity,
    }
    _write_json_atomic(out_dir / "parity_report.json", parity_report_payload)

    return {
        "gpu_benchmark_path": str(out_dir / "gpu_benchmark.json"),
        "parity_report_path": str(out_dir / "parity_report.json"),
        "gpu_benchmark": gpu_benchmark_payload,
        "parity_report": parity_report_payload,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run consolidated GPU microbenchmark, mode comparison, and parity verification"
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--baseline-run-dir", type=Path, default=DEFAULT_BASELINE_RUN_DIR)
    parser.add_argument("--baseline-metadata", type=Path, default=DEFAULT_REF_METADATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--v0-repro-dir", type=Path, default=DEFAULT_V0_REPRO_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--micro-batch", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=65536)
    parser.add_argument("--mode-compare-epochs", type=int, default=3)
    parser.add_argument("--full-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--skip-dataset-hash", action="store_true")
    parser.add_argument("--skip-evaluate-global", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    res = run_benchmark(
        cache_dir=args.cache_dir,
        parquet=args.parquet,
        manifest=args.manifest,
        baseline_run_dir=args.baseline_run_dir,
        baseline_metadata=args.baseline_metadata,
        out_dir=args.out_dir,
        v0_repro_dir=args.v0_repro_dir,
        device=args.device,
        seed=args.seed,
        micro_batch=args.micro_batch,
        eval_batch_size=args.eval_batch_size,
        mode_compare_epochs=args.mode_compare_epochs,
        full_epochs=args.full_epochs,
        patience=args.patience,
        skip_dataset_hash=args.skip_dataset_hash,
        skip_evaluate_global=args.skip_evaluate_global,
    )
    print(
        json.dumps(
            {
                "gpu_benchmark_path": res["gpu_benchmark_path"],
                "parity_report_path": res["parity_report_path"],
                "chunked_steady_epoch_s": res["gpu_benchmark"]["measured"]["full_runs"][
                    "parity_gpu_resident_chunked"
                ]["steady_state_epoch_seconds"],
                "global_steady_epoch_s": res["gpu_benchmark"]["measured"]["full_runs"][
                    "full_gpu_resident_global"
                ]["steady_state_epoch_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
