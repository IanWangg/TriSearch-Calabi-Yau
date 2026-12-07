"""Validate five favorable starts and run the existing CPU Mori cap benchmark."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[2]
sys.path.insert(0, str(REPO))

from cytools import Polytope
from eval.config import EvaluationSpec, load_evaluation_config
from eval.policy import EvaluationPolicy
from eval.setup import load_eval_setup
from eval.sweep.mori_cap_rl_befs_comparison_20261029.scripts import run_study as shared_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu_ids", type=int, nargs=20, required=True)
    parser.add_argument("--validate_only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("TRISEARCH_CPU_ONLY") != "1":
        parser.error("TRISEARCH_CPU_ONLY=1 and tools/cpu_runtime on PYTHONPATH are required")
    if len(set(args.cpu_ids)) != 20 or not set(args.cpu_ids) <= os.sched_getaffinity(0):
        parser.error("Provide 20 distinct available CPUs")
    specs = {method: EvaluationSpec(**load_evaluation_config(STUDY / "configs" / (method + ".json")))
             for method in shared_study.METHODS}
    setup = load_eval_setup(REPO / "eval/data/setups/h11_30_favorable_5_polytopes_1_start_seed_0")
    for spec in specs.values():
        if (not spec.force_cpu or spec.mori_cap_backend != "mosek" or spec.reward_function != "min_mori_cap"
                or spec.favorable is not True or spec.num_polytopes != 5 or spec.num_starts != 1
                or spec.objective_budget != 1000):
            raise ValueError("This study requires CPU/MOSEK, five favorable polytopes, one start, and budget 1000")
        setup.validate(spec)
    polytopes = []
    for row in setup.rows:
        polytope = Polytope(row["vertices"])
        h11 = int(polytope.h11(lattice="N"))
        favorable = bool(polytope.is_favorable(lattice="N"))
        if not favorable or h11 != 30 or len(row["frst_list"]) != 1:
            raise ValueError(f"Invalid favorable h11=30 input at polytope {row['polytope_index']}")
        item = dict(polytope_index=row["polytope_index"], h11=h11, favorable=favorable, num_starts=1)
        polytopes.append(item)
        print(json.dumps(item), flush=True)
    checkpoints = json.loads((STUDY / "configs/checkpoint_manifest.json").read_text())
    for method, info in checkpoints.items():
        if hashlib.sha256((REPO / info["checkpoint"]).read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {method}")
        policy = EvaluationPolicy.from_spec(specs[method])
        if policy.device.type != "cpu":
            raise ValueError("Policy was not loaded on CPU")
        del policy
    shared_study.write_json(STUDY / "validation.json", dict(
        status="complete", recorded_at=datetime.now(timezone.utc).isoformat(),
        setup_id=setup.setup_id, setup_path=str(setup.path), polytopes=polytopes,
        cpu_only=True, mori_cap_backend="mosek", checkpoints=checkpoints,
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shared_runner_sha256=hashlib.sha256(Path(shared_study.__file__).read_bytes()).hexdigest()))
    print("Validated all five favorable polytopes and both CPU checkpoints", flush=True)
    if not args.validate_only:
        # Reuse the original launcher, accounting, failure handling and analysis.
        # This assignment is process-local; the previous study files are untouched.
        shared_study.STUDY = STUDY
        shared_study.run_phase("full", specs, setup, args.cpu_ids)


if __name__ == "__main__":
    main()
