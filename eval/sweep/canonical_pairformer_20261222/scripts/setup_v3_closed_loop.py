"""Generate all 9 V3 Face Quota closed-loop evaluation configs (Volume, Axion, Mori x h=30, 35, 50)."""

from __future__ import annotations

import json
from pathlib import Path

STUDY = Path("eval/sweep/canonical_pairformer_20261222")
CFG_DIR = STUDY / "configs" / "closed_loop_v3"
CFG_DIR.mkdir(parents=True, exist_ok=True)

TASKS = {
    "volume": {
        "ckpt_dir": STUDY / "checkpoints" / "volume_r2_v3",
        "scales": (30, 35, 50),
    },
    "axion": {
        "ckpt_dir": STUDY / "checkpoints" / "axion_r2_v3",
        "scales": (30, 35, 50),
    },
    "mori": {
        "ckpt_dir": STUDY / "checkpoints" / "mori_r2_v3",
        "scales": (30, 35, 50),
    },
}

for task, info in TASKS.items():
    ckpts = [str(info["ckpt_dir"] / f"r2_v3_s{s}.pt") for s in (0, 1, 2)]
    for cp in ckpts:
        assert Path(cp).exists(), f"Missing checkpoint: {cp}"
    for h in info["scales"]:
        seed_name = "r2_face_strat_c1" if (task == "volume" and h == 30) else "r2_dpp_map"
        out_dir = STUDY / "results" / "closed_loop_v3" / f"{task}_h{h}"
        (out_dir / "queries").mkdir(parents=True, exist_ok=True)
        spec = [
            {
                "name": "v3_quota_r0",
                "kind": "surrogate",
                "rollout_seed_name": seed_name,
                "mutations_per_parent": 16,
                "pool_size": 128,
                "face_cap": 1,
                "selection_rule": "face_stratified",
                "checkpoints": ckpts,
                "trace_dir": str(out_dir / "queries"),
            }
        ]
        cfg_path = CFG_DIR / f"{task}_h{h}.json"
        cfg_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"[WROTE] {cfg_path} (seed_name={seed_name})")
