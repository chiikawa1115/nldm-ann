"""PLAN v4 M0 checks run on the GPU host after `scripts/plan_v4_w2.py`.

  python scripts/plan_v4_m0_checks.py manifest-diff
      Compare regenerated manifests with the committed (git HEAD) versions.
      PASS only if every change is one of ALLOWED_NEW_FIELDS being added
      (first run after commit 2a6ac12) or nothing changed at all.
  python scripts/plan_v4_m0_checks.py near-zero
      Count |y| < 1 ps rows in the feature cache target (EXPERIMENT_PLAN
      near-zero rule) and write experiments/plan_v4/m0/near_zero_stats.json.
      Exit 1 if the fraction exceeds 1% (the plan says: stop and re-discuss).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

MANIFEST_DIR = "experiments/plan_v4/manifests"
ALLOWED_NEW_FIELDS = {"validation_rule", "validation_rows_by_seed"}
# Rewritten on every run; only provenance and the per-file hashes may differ.
INDEX_FILE = "manifest_index.json"
NEAR_ZERO_PS = 1.0
NEAR_ZERO_MAX_FRACTION = 0.01


def _git_show(rel_path: str) -> str | None:
    result = subprocess.run(["git", "show", f"HEAD:{rel_path}"], cwd=REPO,
                            capture_output=True, text=True, encoding="utf-8")
    return result.stdout if result.returncode == 0 else None


def manifest_diff() -> int:
    problems, added, unchanged = [], 0, 0
    for path in sorted((REPO / MANIFEST_DIR).glob("*.json")):
        if path.name == INDEX_FILE:
            continue
        old_text = _git_show(f"{MANIFEST_DIR}/{path.name}")
        if old_text is None:
            problems.append(f"{path.name}: new file not in git HEAD")
            continue
        old, new = json.loads(old_text), json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in old.keys() & new.keys() if old[k] != new[k])
        removed = sorted(old.keys() - new.keys())
        extra = sorted(new.keys() - old.keys())
        if changed or removed or (set(extra) - ALLOWED_NEW_FIELDS):
            problems.append(f"{path.name}: changed={changed} removed={removed} added={extra}")
        elif extra:
            added += 1
        else:
            unchanged += 1
    csv = f"{MANIFEST_DIR}/L0_table_sample.csv"
    if _git_show(csv) != (REPO / csv).read_text(encoding="utf-8"):
        problems.append("L0_table_sample.csv differs from git HEAD")
    print(json.dumps({"only_allowed_fields_added": added, "unchanged": unchanged,
                      "problems": problems}, indent=2, ensure_ascii=False))
    print("MANIFEST-DIFF PASS" if not problems else "MANIFEST-DIFF FAIL")
    return 0 if not problems else 1


def near_zero(cache_dir: Path) -> int:
    from plan_v4_data import write_json
    from plan_v4_w2 import FEATURE_CODE, code_hash
    # Older caches (previous feature code) may sit in the same folder; use the current one.
    suffix = f"_{code_hash(FEATURE_CODE)[:12]}"
    stems = sorted(p.stem for p in cache_dir.glob(f"features_*{suffix}.json"))
    if len(stems) != 1:
        raise SystemExit(f"expected one cache JSON ending {suffix} in {cache_dir}, found {stems}")
    y = np.load(cache_dir / f"{stems[0]}_target.npy").astype(np.float64)
    small = np.abs(y) < NEAR_ZERO_PS
    stats = {
        "cache_stem": stems[0], "threshold_ps": NEAR_ZERO_PS, "rows": int(y.size),
        "rows_abs_below_threshold": int(small.sum()),
        "fraction_abs_below_threshold": float(small.mean()),
        "rows_negative": int((y < 0).sum()),
        "rows_zero": int((y == 0).sum()),
        "min_ps": float(y.min()), "p001_ps": float(np.percentile(y, 0.1)),
        "max_fraction_allowed": NEAR_ZERO_MAX_FRACTION,
    }
    stats["status"] = "PASS" if stats["fraction_abs_below_threshold"] <= NEAR_ZERO_MAX_FRACTION else "FAIL"
    write_json(REPO / "experiments/plan_v4/m0/near_zero_stats.json", stats)
    print(json.dumps(stats, indent=2))
    print(f"NEAR-ZERO {stats['status']}")
    return 0 if stats["status"] == "PASS" else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["manifest-diff", "near-zero"])
    parser.add_argument("--cache-dir", type=Path, default=REPO / "data/cache/plan_v4")
    args = parser.parse_args()
    sys.exit(manifest_diff() if args.check == "manifest-diff" else near_zero(args.cache_dir))


if __name__ == "__main__":
    main()
