"""M2 batch runner (scripts/plan_v4_m2_batch.py) and E2 feature-side leakage tests, on CPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts", REPO / "tests"):
    sys.path.insert(0, str(_p))

import plan_v4_m2_batch as batch  # noqa: E402
import plan_v4_train as p4t  # noqa: E402
from test_plan_v4_m1 import TYPES, _records, m1_env  # noqa: E402, F401
from test_plan_v4_train import _build_synthetic_cache, _e2_cache, _small_kwargs  # noqa: E402

SMALL = ["--hidden-dims", "8", "--epochs", "2", "--patience", "2", "--device", "cpu"]


def _run(tmp_path: Path, *argv: str, stem: str = "features_synthetic") -> int:
    with pytest.raises(SystemExit) as exc:
        batch.main([*argv, "--cache-dir", str(tmp_path / "base" / "cache"), "--cache-stem", stem])
    return exc.value.code


def _assert_same_model(a: Path, b: Path) -> None:
    ck_a, ck_b = (p4t.torch.load(d / "model.pt", weights_only=False) for d in (a, b))
    for k, v in ck_a["state_dict"].items():
        assert p4t.torch.equal(v, ck_b["state_dict"][k]), k
    np.testing.assert_array_equal(ck_a["x_mean"], ck_b["x_mean"])
    np.testing.assert_array_equal(ck_a["x_std"], ck_b["x_std"])
    assert ck_a["target_transform"] == ck_b["target_transform"]
    assert ck_a["epochs_trained"] == ck_b["epochs_trained"]


# ----------------------------------------------------------------------------- leakage

FORBIDDEN = ["pin_cap_own", "related_pin_cap_missing", "process_code", "nom_voltage_v",
             "nom_temperature_c"]


@pytest.mark.parametrize("column, must_change", [(FORBIDDEN, False), (["log_slew"], True)])
def test_heldout_vt_own_features_never_reach_e2_mlp(tmp_path: Path, column, must_change) -> None:
    """Corrupting the held-out VT's own pin caps and PVT columns must change nothing: weights,
    normalization and test predictions stay bit-identical. Control: corrupting an allowed feature
    of the same rows does change the predictions, so the corruption reaches the model input."""
    outs = []
    for name in ("clean", "poisoned"):
        root = tmp_path / name
        root.mkdir()
        cache_dir, stem, manifest_path = _e2_cache(root)
        if name == "poisoned":
            index = pd.read_parquet(cache_dir / f"{stem}_index.parquet")
            meta = json.loads((cache_dir / f"{stem}.json").read_text(encoding="utf-8"))
            x = np.load(cache_dir / f"{stem}.npy")
            held = (index["vt_class"] == "LVT").to_numpy()
            assert held.any()
            for c in column:
                x[held, meta["columns"].index(c)] = 1.0e4
            np.save(cache_dir / f"{stem}.npy", x)
        p4t.run_training(cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path,
                         seed=11, out_dir=root / "out", **_small_kwargs())
        outs.append(root / "out")
    _assert_same_model(*outs)  # held-out rows are never trained on, whichever column is corrupted
    pred = [np.load(o / p4t.TEST_PRED_FILE)["pred_ps"] for o in outs]
    assert np.array_equal(*pred) is not must_change


# ----------------------------------------------------------------------------- trainer guards

@pytest.mark.parametrize("build", [_e2_cache, _build_synthetic_cache])
def test_shared_context_gives_identical_runs(tmp_path: Path, build) -> None:
    cache_dir, stem, manifest_path = build(tmp_path)
    common = dict(cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path, seed=11,
                  types=["INV"], **_small_kwargs())
    p4t.run_training(out_dir=tmp_path / "plain", **common)
    context = p4t.load_context(cache_dir, manifest_path, 11, stem)
    for name in ("shared1", "shared2"):  # the second use proves the context is not consumed
        p4t.run_training(out_dir=tmp_path / name, context=context, **common)
        _assert_same_model(tmp_path / "plain", tmp_path / name)
        a, b = (np.load(tmp_path / n / p4t.TEST_PRED_FILE) for n in ("plain", name))
        for key in ("rows", "y_true", "pred_ps"):
            np.testing.assert_array_equal(a[key], b[key])


def test_context_of_another_seed_is_refused(tmp_path: Path) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    context = p4t.load_context(cache_dir, manifest_path, 23, stem)
    with pytest.raises(ValueError, match="another cache, manifest or seed"):
        p4t.run_training(cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path,
                         seed=11, out_dir=tmp_path / "out", context=context, **_small_kwargs())


def test_unknown_type_is_refused_even_beside_a_valid_one(tmp_path: Path) -> None:
    cache_dir, stem, manifest_path = _e2_cache(tmp_path)
    with pytest.raises(ValueError, match="unknown topology types.*INVV"):
        p4t.run_training(cache_dir=cache_dir, cache_stem=stem, manifest_path=manifest_path,
                         seed=11, out_dir=tmp_path / "out", types=["INV", "INVV"],
                         **_small_kwargs())


# ----------------------------------------------------------------------------- batch runner

def test_locked_defaults_are_plan_s3() -> None:
    assert batch.LOCKED == {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-5,
                            "micro_batch": 1024, "epochs": 3000, "patience": 150}


def test_batch_output_is_scored_by_the_aggregator_and_resumes(m1_env, tmp_path, monkeypatch) -> None:  # noqa: F811
    import plan_v4_m2 as m2
    make, _, _ = m1_env
    _, out, preds = make()
    runs = tmp_path / "runs"
    argv = ["--runs-root", str(runs), "--exp", "E2", "E1", "--seeds", "11", "--open-test", *SMALL]
    assert _run(tmp_path, *argv) == 0
    assert len(list(runs.rglob("config.json"))) == 5 * len(TYPES)  # 4 E2 folds + 1 E1 manifest

    m2.main(["aggregate", "--runs-root", str(runs), "--exp", "E1", "E2",
             "--cache-dir", str(tmp_path / "base" / "cache"), "--cache-stem", "features_synthetic",
             "--out-root", str(out), "--pred-root", str(preds)])
    assert len(_records(out / "mlp_l1" / "E2.jsonl")) == 4
    assert len(_records(out / "mlp_l1" / "E1.jsonl")) == 1

    # resume: an unfinished run (no config.json) is the only one trained again
    (runs / "E2_LVT" / "s11" / "INV" / "config.json").unlink()
    calls = []
    orig = p4t.run_training
    monkeypatch.setattr(p4t, "run_training", lambda **kw: calls.append(kw["types"]) or orig(**kw))
    assert _run(tmp_path, *argv) == 0
    assert calls == [["INV"]]


def test_batch_refuses_to_mix_settings_in_one_root(m1_env, tmp_path) -> None:  # noqa: F811
    m1_env[0]()
    argv = ["--runs-root", str(tmp_path / "runs"), "--manifests", "E2_LVT", "--seeds", "11",
            "--types", "INV", "--no-test", *SMALL]
    assert _run(tmp_path, *argv) == 0
    assert "other settings" in str(_run(tmp_path, *argv, "--lr", "0.01"))


def test_tuned_settings_cannot_open_the_test_set_by_accident(m1_env, tmp_path) -> None:  # noqa: F811
    m1_env[0]()
    message = _run(tmp_path, "--runs-root", str(tmp_path / "runs"), "--lr", "0.01")
    assert "--no-test" in str(message)
    assert not (tmp_path / "runs").exists()


def test_failed_type_is_logged_and_the_batch_goes_on(m1_env, tmp_path, monkeypatch) -> None:  # noqa: F811
    m1_env[0]()
    orig = p4t.run_training

    def flaky(**kw):
        if kw["types"] == ["INV"]:
            raise RuntimeError("boom")
        return orig(**kw)

    monkeypatch.setattr(p4t, "run_training", flaky)
    runs = tmp_path / "runs"
    assert _run(tmp_path, "--runs-root", str(runs), "--manifests", "E2_LVT", "--seeds", "11",
                "--no-test", *SMALL) == 1
    failures = _records(runs / "failures.jsonl")
    assert [f["run"] for f in failures] == ["E2_LVT/s11/INV"] and "boom" in failures[0]["error"]
    assert len(list(runs.rglob("config.json"))) == len(TYPES) - 1


# ----------------------------------------------------------------------------- refit floor (S16)

def test_runs_from_before_the_refit_floor_still_resume(m1_env, tmp_path, monkeypatch) -> None:  # noqa: F811
    m1_env[0]()
    argv = ["--runs-root", str(tmp_path / "runs"), "--manifests", "E2_LVT", "--seeds", "11",
            "--types", "INV", "--open-test", *SMALL]
    assert _run(tmp_path, *argv) == 0
    path = tmp_path / "runs" / "E2_LVT" / "s11" / "INV" / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["min_refit_updates"]
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(p4t, "run_training", lambda **kw: pytest.fail("trained again"))
    assert _run(tmp_path, *argv) == 0


def test_refit_floor_retrains_only_the_short_models(m1_env, tmp_path, monkeypatch) -> None:  # noqa: F811
    import plan_v4_m2 as m2
    make, _, _ = m1_env
    _, out, preds = make()
    old, new = tmp_path / "old", tmp_path / "new"
    argv = ["--exp", "E2", "--manifests", "E2_LVT", "--seeds", "11", "--open-test",
            "--micro-batch", "100000", *SMALL]
    assert _run(tmp_path, "--runs-root", str(old), *argv) == 0
    for topology in TYPES:  # one update per epoch: only INV is below a floor of 2 updates
        path = old / "E2_LVT" / "s11" / topology / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        metrics["refit"]["epochs"] = 1 if topology == "INV" else 2
        path.write_text(json.dumps(metrics), encoding="utf-8")

    calls = []
    orig = p4t.run_training
    monkeypatch.setattr(p4t, "run_training", lambda **kw: calls.append(kw["types"]) or orig(**kw))
    floor = ["--runs-root", str(new), *argv, "--min-refit-updates", "2", "--reuse-from", str(old)]
    assert _run(tmp_path, *floor) == 0
    assert calls == [["INV"]]
    for topology in TYPES:
        run = new / "E2_LVT" / "s11" / topology
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        assert config["min_refit_updates"] == 2
        assert ("reused_from" in config) is (topology != "INV")
        if topology != "INV":
            _assert_same_model(old / "E2_LVT" / "s11" / topology, run)
    assert json.loads((new / "E2_LVT" / "s11" / "INV" / "metrics.json").read_text(
        encoding="utf-8"))["refit"]["epochs"] == 2

    assert _run(tmp_path, *floor) == 0  # the same command resumes: nothing is trained again
    assert calls == [["INV"]]
    m2.main(["aggregate", "--runs-root", str(new), "--exp", "E2", "--method", "mlp_l1_min_refit",
             "--cache-dir", str(tmp_path / "base" / "cache"), "--cache-stem", "features_synthetic",
             "--out-root", str(out), "--pred-root", str(preds)])
    assert len(_records(out / "mlp_l1_min_refit" / "E2.jsonl")) == 1


@pytest.mark.parametrize("extra, message", [
    (["--exp", "E2"], "--open-test"),
    (["--exp", "E2", "E1", "--open-test"], "--exp E2"),
    (["--exp", "E2", "--no-test"], "without --no-test"),
    (["--exp", "E2", "--open-test", "--reuse-from", "no_such_root"], "existing runs root"),
])
def test_refit_floor_guards(m1_env, tmp_path, extra, message) -> None:  # noqa: F811
    m1_env[0]()
    argv = ["--runs-root", str(tmp_path / "runs"), "--min-refit-updates", "500", *extra]
    assert message in str(_run(tmp_path, *argv))
    assert not (tmp_path / "runs").exists()


# ----------------------------------------------------------------------------- M2-10 selector

def _fake_m2_10_tree(root: Path, m1, score_fn, *, types=None, stem: str = "features_synthetic") -> None:
    import hashlib
    import plan_v4_m2 as m2

    use_types = m2.M2_10_TYPES if types is None else types
    e2 = m1.load_manifests(["E2"])
    shas = {
        name: hashlib.sha256((m1.MANIFEST_DIR / f"{name}.json").read_bytes()).hexdigest()
        for name, _ in e2
    }
    for cand, hp in m2.M2_10_CANDIDATES.items():
        for fold, _ in e2:
            for seed in m2.M2_10_SEEDS:
                for topology in use_types:
                    d = root / cand / fold / f"s{seed}" / topology
                    d.mkdir(parents=True, exist_ok=True)
                    cfg = {
                        "manifest": str(m1.MANIFEST_DIR / f"{fold}.json"),
                        "manifest_sha256": shas[fold],
                        "cache_stem": stem,
                        "experiment": "E2",
                        "seed": seed,
                        "types": [topology],
                        "target_transform": {"kind": "zscore", "mean": 0.0, "std": 1.0, "shift": 0.0},
                        **hp,
                        **m2.LOCKED_S3_BUDGET,
                        **m2.FIXED_S3_SELECT,
                    }
                    metrics = {
                        "validation": {"macro": {"MAE": float(score_fn(cand, fold, seed, topology))}},
                        "test": None,
                        "best_epoch": 20,
                        "epochs_run": 170,
                        "stage1_hit_epoch_cap": False,
                    }
                    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_m2_10_locked_candidates_match_next_steps_spec() -> None:
    import plan_v4_m2 as m2

    assert m2.M2_10_CANDIDATES == {
        "C0": {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-5},
        "C1": {"hidden_dims": [64, 64], "lr": 1e-3, "weight_decay": 1e-5},
        "C2": {"hidden_dims": [256, 256, 128], "lr": 1e-3, "weight_decay": 1e-5},
        "C3": {"hidden_dims": [128, 128, 64], "lr": 3e-4, "weight_decay": 1e-5},
        "C4": {"hidden_dims": [128, 128, 64], "lr": 3e-3, "weight_decay": 1e-5},
        "C5": {"hidden_dims": [128, 128, 64], "lr": 1e-3, "weight_decay": 1e-3},
        "C6": {"hidden_dims": [256, 256, 128], "lr": 3e-4, "weight_decay": 1e-3},
    }
    assert m2.M2_10_TYPES == ("INV", "BUF", "NAND2", "XNOR2", "AO21", "AOI22", "OA21", "OAI22")
    assert m2.M2_10_SEEDS == (11, 23)
    assert m2.M2_10_MIN_REL_IMPROVEMENT == 0.02


def test_m2_10_select_per_fold_2pct_rule_and_test_tamper_invariance(m1_env, tmp_path) -> None:  # noqa: F811
    import plan_v4_m1 as m1
    import plan_v4_m2 as m2

    m1_env[0]()
    root = tmp_path / "m2_10"

    def score_fn(cand: str, fold: str, seed: int, topology: str) -> float:
        if fold == "E2_SLVT":
            return 10.0 if cand == "C0" else (9.81 if cand == "C1" else 11.0)  # 1.9% < 2%
        if fold == "E2_LVT":
            if cand == "C0":
                return 10.0
            if cand == "C3":
                # seed 11 mean = (7*1.5 + 13.5)/8 = 3.0; seed 23 mean = 16.5; eq mean = 9.75 (2.5%)
                if seed == 11:
                    return 13.5 if topology == "OAI22" else 1.5
                return 16.5
            return 10.5
        if fold == "E2_RVT":
            return 10.0 if cand == "C0" else (100.0 if cand == "C6" else 10.5)
        if fold == "E2_SRAM":
            return 10.0 if cand == "C0" else (8.8 if cand == "C6" else 10.5)  # 12.0% >= 2%
        raise AssertionError(fold)

    _fake_m2_10_tree(root, m1, score_fn)
    out_clean = tmp_path / "sel_clean.json"
    m2.main(["select", "--runs-root", str(root), "--out", str(out_clean)])
    clean_text = out_clean.read_text(encoding="utf-8")
    report = json.loads(clean_text)

    assert report["n_runs_total"] == 448
    assert report["changed_folds"] == ["E2_LVT", "E2_SRAM"]
    assert report["folds"]["E2_SLVT"]["selected_candidate"] == "C0"
    assert report["folds"]["E2_SLVT"]["changed_from_c0"] is False
    assert report["folds"]["E2_SLVT"]["best_candidate"] == "C1"
    assert report["folds"]["E2_LVT"]["selected_candidate"] == "C3"
    assert report["folds"]["E2_LVT"]["changed_from_c0"] is True
    assert report["folds"]["E2_LVT"]["candidate_scores"]["C3"]["mean_val_macro_MAE"] == pytest.approx(9.75)
    assert report["folds"]["E2_LVT"]["best_rel_improvement_vs_c0"] == pytest.approx(0.025)
    assert report["folds"]["E2_RVT"]["selected_candidate"] == "C0"
    assert report["folds"]["E2_SRAM"]["selected_candidate"] == "C6"
    assert report["folds"]["E2_SRAM"]["best_rel_improvement_vs_c0"] == pytest.approx(0.12)

    # Tamper with metrics.json["test"] across all 448 files: selection output must be identical.
    fake_tests = [
        {"macro": {"MAE": -1e9}},
        {"macro": {"MAE": 1e308}},
        "tampered-test-field",
        999999.0,
    ]
    for i, path in enumerate(sorted(root.rglob("metrics.json"))):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["test"] = fake_tests[i % len(fake_tests)]
        path.write_text(json.dumps(data), encoding="utf-8")
    out_tampered = tmp_path / "sel_tampered.json"
    m2.main(["select", "--runs-root", str(root), "--out", str(out_tampered)])
    assert out_tampered.read_text(encoding="utf-8") == clean_text


@pytest.mark.parametrize("case, match", [
    ("missing", "missing"),
    ("bad_hp", "settings differ"),
    ("not_no_test", "settings differ"),
    ("has_test_pred", "test_pred.npz"),
    ("mixed_stem", "cache_stem"),
    ("bad_sha", "manifest_sha256"),
])
def test_m2_10_select_refuses_invalid_inputs(m1_env, tmp_path, case: str, match: str) -> None:  # noqa: F811
    import plan_v4_m1 as m1
    import plan_v4_m2 as m2

    m1_env[0]()
    root = tmp_path / f"bad_{case}"
    _fake_m2_10_tree(root, m1, lambda *_: 5.0)
    target = root / "C2" / "E2_SLVT" / "s11" / "INV"
    if case == "missing":
        (target / "config.json").unlink()
    elif case == "bad_hp":
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        cfg["lr"] = 9e-3
        (target / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    elif case == "not_no_test":
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        cfg["no_test"] = False
        (target / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    elif case == "has_test_pred":
        np.savez_compressed(target / "test_pred.npz", rows=np.array([0]), y_true=np.array([1.0]),
                            pred_ps=np.array([1.0]))
    elif case == "mixed_stem":
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        cfg["cache_stem"] = "features_other"
        (target / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    elif case == "bad_sha":
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        cfg["manifest_sha256"] = "0" * 64
        (target / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match=match):
        m2.main(["select", "--runs-root", str(root), "--out", str(tmp_path / f"out_{case}.json")])
