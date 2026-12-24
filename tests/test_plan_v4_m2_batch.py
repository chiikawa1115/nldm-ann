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
