import sys
from pathlib import Path

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from arc_features import (
    MAX_PINS, WHEN_SLOT_DONT_CARE, WHEN_SLOT_SELF, WHEN_SLOT_UNUSED, arc_feature_frame,
    canonical_pins, parse_sop, pin_structure, when_slots,
)
from conflict_report import _conflict_mask, _row_hash
from plan_v4_features import (
    PIN_CAP_COLUMNS, RAW_PIN_CAP_COLUMN, build_v4_feature_frame, column_groups,
    reference_pin_caps,
)
from plan_v4_splits import (
    SEEDS, assert_group_disjoint, assert_validation_disjoint, e1_manifests, e2_manifests,
    e3_manifests, e4_manifests, l0_table_sample, random_point_test_mask, resolve_labels,
    resolve_split, validation_vt,
)
from test_plan_v4_w1 import golden_rows

AO21 = "(A1 * A2) + (B)"


def test_parse_sop_and_canonical_order():
    assert parse_sop("") == ()
    assert parse_sop("(A * !B) + (C)") == ({"A": 1, "B": 0}, {"C": 1})
    assert parse_sop("!A") == ({"A": 0},)
    assert canonical_pins("(C1 * A2) + (B) + (A1)") == ("A1", "A2", "B", "C1")
    with pytest.raises(ValueError):
        parse_sop("(A ^ B)")


def test_pin_structure_matches_boolean_reasoning():
    # AO21 = A1*A2 + B: B flips Y unless A1*A2 is 1 -> 3/4; A1 flips Y iff A2=1 and B=0 -> 1/4.
    infl_b, n_terms_b, len_b, group_b, func_terms, n_inputs = pin_structure(AO21, "B")
    assert (infl_b, n_terms_b, len_b, group_b, func_terms, n_inputs) == (0.75, 1, 1, 1, 2, 3)
    infl_a1, _, len_a1, group_a1, _, _ = pin_structure(AO21, "A1")
    assert (infl_a1, len_a1, group_a1) == (0.25, 2, 2)
    assert pin_structure("!A", "A")[0] == 1.0
    assert pin_structure("(A * !B) + (!A * B)", "A")[0] == 1.0   # XOR
    with pytest.raises(ValueError):
        pin_structure(AO21, "C")


def test_when_slots_encoding():
    slots = when_slots(AO21, "B", "(A1 * !A2)")
    assert slots[:3] == (1.0, 0.0, WHEN_SLOT_SELF)
    assert slots[3:MAX_PINS] == (WHEN_SLOT_UNUSED,) * (MAX_PINS - 3)
    assert slots[-1] == 1.0
    # Two product terms disagreeing on A2 -> mean 0.5; A1 absent from one -> don't care mixes in.
    multi = when_slots(AO21, "B", "(A1 * A2) + (!A2)")
    assert multi[0] == pytest.approx((1 + WHEN_SLOT_DONT_CARE) / 2) and multi[1] == 0.5
    assert multi[-1] == 2.0
    empty = when_slots(AO21, "A1", "")
    assert empty[:3] == (WHEN_SLOT_SELF, WHEN_SLOT_DONT_CARE, WHEN_SLOT_DONT_CARE)
    assert empty[-1] == 0.0
    with pytest.raises(ValueError):
        when_slots(AO21, "B", "(B * A1)")       # when may not constrain the related pin
    with pytest.raises(ValueError):
        when_slots(AO21, "B", "(D)")             # unknown pin


def ao21_rows():
    """Two arcs of one pin that differ only in `when` and have different delays."""
    base = golden_rows(cells=("INVx1",))
    base = base[(base["vt_class"] == "RVT") & (base["corner"] == "TT")]
    frames = []
    for offset, (pin, when, sense) in enumerate([("B", "(A1 * !A2)", "positive_unate"),
                                                 ("B", "(!A1 * A2)", "positive_unate"),
                                                 ("A1", "", "positive_unate")]):
        frames.append(base.assign(cell_base="AO21x1_ASAP7_75t", cell="AO21x1_ASAP7_75t_R",
                                  logic_function=AO21, related_pin=pin, when=when,
                                  timing_sense=sense, value=base["value"] + offset,
                                  n_input_pins=3, logic_class="AO"))
    return pd.concat(frames, ignore_index=True)


def test_arc_features_remove_when_conflict():
    rows = ao21_rows()
    from features import build_feature_frame
    assert _conflict_mask(_row_hash(build_feature_frame(rows)), rows["value"]).all()
    arcs = arc_feature_frame(rows)
    combined = pd.concat([build_feature_frame(rows), arcs], axis=1)
    assert not _conflict_mask(_row_hash(combined), rows["value"]).any()
    assert arcs.index.equals(rows.index)


def test_arc_features_output_index_for_multi_output_cell():
    rows = ao21_rows().head(18).copy()
    rows["output_pin"] = ["CON"] * 9 + ["SN"] * 9
    assert sorted(arc_feature_frame(rows)["output_index"].unique()) == [0.0, 1.0]


def test_reference_pin_caps_never_use_heldout_values():
    rows = golden_rows(cells=("INVx1",))
    rows["related_pin_cap_ff"] = rows["vt_class"].map(
        {"SLVT": 1.0, "LVT": 2.0, "RVT": 3.0, "SRAM": 4.0}) + rows["corner"].map(
        {"FF": 0.1, "TT": 0.2, "SS": 0.3})
    caps = reference_pin_caps(rows)
    assert np.allclose(caps["pin_cap_ref_vt"], 3.0 + rows["corner"].map({"FF": .1, "TT": .2, "SS": .3}))
    assert np.allclose(caps["pin_cap_ref_tt"], rows["vt_class"].map(
        {"SLVT": 1.2, "LVT": 2.2, "RVT": 3.2, "SRAM": 4.2}))
    # E2 holding out SRAM: the feature must equal for SRAM and RVT rows of the same corner.
    tt = rows["corner"] == "TT"
    assert caps.loc[tt & (rows["vt_class"] == "SRAM"), "pin_cap_ref_vt"].nunique() == 1


def test_v4_feature_frame_shape_and_ordinals():
    rows = golden_rows(cells=("INVx1", "INVx2"))
    features = build_v4_feature_frame(rows)
    assert len(features) == len(rows) and not features.isna().any().any()
    assert features["vt_ordinal"].groupby(rows["vt_class"]).first().to_dict() == {
        "LVT": 1.0, "RVT": 2.0, "SLVT": 0.0, "SRAM": 3.0}
    assert features["corner_ordinal"].groupby(rows["corner"]).first().to_dict() == {
        "FF": 0.0, "SS": 2.0, "TT": 1.0}


def test_raw_pin_cap_is_never_a_base_feature():
    rows = golden_rows(cells=("INVx1", "INVx2"))
    features = build_v4_feature_frame(rows)
    assert RAW_PIN_CAP_COLUMN not in features.columns
    groups = column_groups(list(features.columns))
    assert not any("pin_cap" in c for c in groups["base_other"])
    assert set(groups["pin_cap"]) == set(PIN_CAP_COLUMNS)
    assert set(groups["pvt"]) == {"process_code", "nom_voltage_v", "nom_temperature_c"}
    assert not set(groups["pvt"]) & set(groups["base_other"])
    assert np.allclose(features["pin_cap_own"], rows[RAW_PIN_CAP_COLUMN])
    # Selecting every group except pin_cap must not reveal the row's own pin cap.
    no_cap = [c for name, cols in groups.items() if name != "pin_cap" for c in cols]
    assert not any("pin_cap" in c for c in no_cap)
    with pytest.raises(ValueError):
        column_groups(list(features.columns) + ["extra_pin_cap_ff"])


def test_e2_validation_pin_cap_column_hides_heldout_vt():
    """With the manifest's pin cap column, held-out VT rows look like the reference VT."""
    rows = golden_rows(cells=("INVx1",))
    rows["related_pin_cap_ff"] = rows["vt_class"].map(
        {"SLVT": 1.0, "LVT": 2.0, "RVT": 3.0, "SRAM": 4.0})
    features = build_v4_feature_frame(rows)
    for manifest in e2_manifests("x"):
        column = features[manifest["pin_cap_feature"]]
        held = rows["vt_class"] == manifest["heldout_vt"]
        ref = rows["vt_class"] == manifest["reference_vt"]
        assert column[held].unique().tolist() == column[ref].unique().tolist()
        assert manifest["heldout_vt"] != manifest["reference_vt"]


def test_validation_is_group_level_and_never_touches_test():
    rows = golden_rows(cells=("INVx1", "INVx2", "INVx4"))
    manifests = (e1_manifests("x") + e2_manifests("x") + e3_manifests(catalog_for(rows), "x")
                 + e4_manifests("x"))
    for manifest in manifests:
        test = resolve_labels(rows, manifest) == "test"
        for seed in manifest.get("train_seeds", [manifest.get("split_seed")]):
            split = resolve_split(rows, manifest, seed, fraction=0.3)  # tiny synthetic set
            assert ((split == "test") == test).all()          # test partition unchanged
            assert_validation_disjoint(rows, split, manifest)
            assert (split == "train").any() and "validation_rule" in manifest


def test_e2_validation_vt_rotates_and_excludes_heldout_and_reference():
    for manifest in e2_manifests("x"):
        picked = {validation_vt(manifest, seed) for seed in SEEDS}
        assert manifest["heldout_vt"] not in picked and manifest["reference_vt"] not in picked
        assert len(picked) == 2


def test_validation_check_catches_point_level_and_test_leaks():
    rows = golden_rows(cells=("INVx1", "INVx2", "INVx4"))
    e3 = e3_manifests(catalog_for(rows), "x")[1]
    split = resolve_split(rows, e3, SEEDS[0], fraction=0.3)
    leaked = split.copy()
    leaked[np.flatnonzero(split == "test")[0]] = "validation"   # a test table in validation
    with pytest.raises(AssertionError):
        assert_validation_disjoint(rows, leaked, e3)
    e1 = e1_manifests("x")[0]
    split = resolve_split(rows, e1, e1["split_seed"], fraction=0.3)
    val_rows = np.flatnonzero(split == "validation")
    point_level = split.copy()
    point_level[val_rows[0]] = "train"                          # half a table in validation
    with pytest.raises(AssertionError):
        assert_validation_disjoint(rows, point_level, e1)
    e2 = e2_manifests("x")[0]
    split = resolve_split(rows, e2, SEEDS[0])
    split[np.flatnonzero(split == "validation")[0]] = "train"   # a VT split across partitions
    with pytest.raises(AssertionError):
        assert_validation_disjoint(rows, split, e2)


def test_feature_conflict_gate_detects_when_conflict():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from plan_v4_w2 import feature_conflicts
    from features import build_feature_frame
    rows = ao21_rows()                         # RVT/TT only, so build the v4 columns directly
    base = build_feature_frame(rows).drop(columns=[RAW_PIN_CAP_COLUMN])
    v4 = pd.concat([base, arc_feature_frame(rows)], axis=1).assign(
        pin_cap_own=rows[RAW_PIN_CAP_COLUMN])
    assert feature_conflicts(v4, rows["value"])["rows_all_columns"] == 0
    base = build_feature_frame(rows).drop(columns=[RAW_PIN_CAP_COLUMN])   # 42-dim, no when
    assert feature_conflicts(base.assign(pin_cap_own=0.0), rows["value"])["rows_all_columns"] > 0


def test_random_point_mask_exact_counts_and_seed_dependence():
    rows = golden_rows(cells=("INVx1",))          # tables of 9 points
    mask = random_point_test_mask(rows, 11, 0.2)
    per_table = pd.Series(mask).groupby(rows.groupby(
        ["vt_class", "corner", "table_type"]).ngroup()).sum()
    assert (per_table == 2).all()                  # round(9 * 0.2) = 2
    assert (random_point_test_mask(rows, 11, 0.2) == mask).all()
    assert (random_point_test_mask(rows, 23, 0.2) != mask).any()
    assert (pd.Series(random_point_test_mask(rows, 11, 0.5)).groupby(
        rows.groupby(["vt_class", "corner", "table_type"]).ngroup()).sum() == 4).all()


def catalog_for(rows):
    out = rows.drop_duplicates("cell_base")[["cell_base", "family", "topology_type", "size"]]
    out = out.assign(in_mainline=True)
    out["n_sizes_in_type"] = out.groupby("topology_type")["size"].transform("nunique")
    return out


def test_all_manifests_group_disjoint_on_synthetic_rows():
    rows = golden_rows(cells=("INVx1", "INVx2", "INVx4"))
    manifests = (e1_manifests("x") + e2_manifests("x") + e3_manifests(catalog_for(rows), "x")
                 + e4_manifests("x"))
    assert len(manifests) == 10 + 4 + 3 + 3
    for manifest in manifests:
        labels = resolve_labels(rows, manifest)
        assert_group_disjoint(rows, labels, manifest)
        assert 0 < (labels == "test").sum() < len(rows)


def test_e2_e3_e4_manifest_content():
    e2 = {m["heldout_vt"]: m for m in e2_manifests("x")}
    assert e2["RVT"]["reference_vt"] == "LVT" and e2["SRAM"]["reference_vt"] == "RVT"
    assert e2["RVT"]["pin_cap_feature"] == "pin_cap_ref_vt_lvt"
    rows = golden_rows(cells=("INVx1", "INVx2", "INVx4"))
    regimes = {m["heldout_size"]: m["regime"] for m in e3_manifests(catalog_for(rows), "x")}
    assert regimes == {1.0: "extrapolation", 2.0: "interpolation", 4.0: "extrapolation"}
    e4 = {m["heldout_corner"]: m for m in e4_manifests("x")}
    assert e4["TT"]["primary_claim"] and e4["TT"]["pin_cap_feature"] is None
    assert not e4["FF"]["primary_claim"] and all(m["exploratory"] for m in e4.values())


def test_group_disjoint_check_catches_leak():
    rows = golden_rows(cells=("INVx1",))
    manifest = e2_manifests("x")[0]
    labels = resolve_labels(rows, manifest)
    labels[np.flatnonzero(labels == "test")[0]] = "train"
    with pytest.raises(AssertionError):
        assert_group_disjoint(rows, labels, manifest)
    point = e1_manifests("x")[0]
    labels = resolve_labels(rows, point)
    labels[np.flatnonzero(labels == "train")[0]] = "test"
    with pytest.raises(AssertionError):
        assert_group_disjoint(rows, labels, point)


def _l0_tables(types, n_cells=2, n_pins=2):
    return pd.DataFrame([
        {"cell_base": f"{t}x{c}", "vt_class": vt, "corner": corner, "output_pin": "Y",
         "related_pin": f"A{p}", "timing_sense": "x", "timing_type": "c", "when": "",
         "table_type": kind, "family": fam, "topology_type": t}
        for fam, t in types for c in range(n_cells) for p in range(n_pins)
        for vt in ("SLVT", "LVT", "RVT", "SRAM") for corner in ("FF", "TT", "SS")
        for kind in ("cell_rise", "cell_fall")])


def test_l0_sample_is_stratified_and_deterministic():
    types = [("AO", f"AO{i}") for i in range(4)] + [("SIMPLE", f"NAND{i}") for i in range(5)]
    tables = _l0_tables(types)
    sample = l0_table_sample(tables, seed=1)
    assert len(sample) == 4 * len(types)
    assert sample.equals(l0_table_sample(tables.sample(frac=1.0, random_state=0), seed=1))
    assert not sample.equals(l0_table_sample(tables, seed=2))
    for _, group in sample.groupby(["family", "topology_type"]):
        assert sorted(group["vt_class"]) == sorted(["SLVT", "LVT", "RVT", "SRAM"])
        assert set(group["corner"]) == {"FF", "TT", "SS"}
        assert (group["table_type"] == "cell_rise").sum() == 2
    # The repeated corner is spread over types: 9 types -> 3 extra slots per corner.
    assert sample["corner"].value_counts().to_dict() == {"FF": 12, "TT": 12, "SS": 12}


def test_l0_sample_extra_corner_balanced_when_types_not_multiple_of_three():
    types = [("AO", f"AO{i}") for i in range(7)] + [("OA", f"OA{i}") for i in range(4)]
    sample = l0_table_sample(_l0_tables(types, n_cells=1, n_pins=1), seed=3)
    counts = sample["corner"].value_counts()
    assert len(sample) == 44 and counts.max() - counts.min() <= 1


def test_write_l0_sample_updates_only_the_l0_index_entry(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    from plan_v4_w2 import file_hash, write_l0_sample
    rows = _l0_tables([("AO", "AO21"), ("SIMPLE", "NAND2")])
    index = {"manifests": [{"path": "E1_x.json", "sha256": "abc"}], "count": 1}
    index["L0_table_sample"] = write_l0_sample(rows, tmp_path)
    entry = index["L0_table_sample"]
    csv = tmp_path / "L0_table_sample.csv"
    assert entry["sha256"] == file_hash(csv) and entry["tables"] == 8 and entry["types"] == 2
    assert b"\r" not in csv.read_bytes()
    assert index["manifests"] == [{"path": "E1_x.json", "sha256": "abc"}]
    assert entry["by_vt"] == {"LVT": 2, "RVT": 2, "SLVT": 2, "SRAM": 2}


def test_e2_calibration_cells_exist_in_catalog_with_matching_family():
    import json
    spec = json.loads((REPO / "experiments/plan_v4/E2_calibration_cells.json").read_text("utf-8"))
    catalog = pd.read_csv(REPO / "experiments/plan_v4/w1/cell_type_catalog.csv")
    family = dict(zip(catalog["cell_base"], catalog["family"]))
    mainline = set(catalog.loc[catalog["in_mainline"], "cell_base"])
    pairs = list(spec["primary"]["cells"].items())
    for name in ("two_per_family", "x1_drive"):
        pairs += [(f, c) for f, cells in spec["sensitivity"][name].items() for c in cells]
    pairs += [("INVBUF", c) for c in spec["sensitivity"]["single_inv_all_families"]]
    for fam, cell in pairs:
        assert cell in mainline and family[cell] == fam, cell
    assert sorted(spec["primary"]["cells"]) == ["AO", "INVBUF", "OA", "SIMPLE"]


def test_l0_sample_rejects_type_missing_a_combination():
    tables = _l0_tables([("AO", "AO32")])
    tables = tables[~((tables["vt_class"] == "LVT") & (tables["corner"] == "SS"))]
    with pytest.raises(ValueError, match="AO32 lacks"):
        l0_table_sample(tables, seed=1)


def test_written_artifacts_use_lf_only(tmp_path):
    from plan_v4_data import write_json
    write_json(tmp_path / "a.json", {"k": [1, 2]})
    assert b"\r" not in (tmp_path / "a.json").read_bytes()
    from cell_type_catalog import build_catalog
    from test_plan_v4_w1 import catalog_inputs
    cells, counts = catalog_inputs([("INVx1", "INVBUF"), ("INVx2", "INVBUF")])
    build_catalog(cells, counts).to_csv(tmp_path / "c.csv", index=False, lineterminator="\n")
    assert b"\r" not in (tmp_path / "c.csv").read_bytes()
