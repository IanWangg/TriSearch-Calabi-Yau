"""Run waves of GPU jobs persistently via setsid nohup on Socket 1 + GPUs 4-6."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALLOWED_GPUS, STUDY_DIR, wait_for_ram_cushion, launch_persistent  # noqa: E402


def _alive(pid: int) -> bool:
    stat_p = Path(f"/proc/{pid}/stat")
    if not stat_p.exists():
        return False
    try:
        state = stat_p.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except OSError:
        return False


def run_wave(jobs: list[dict], max_concurrent: int = 3) -> None:
    pending = list(jobs)
    active: dict[int, dict] = {}
    free_gpus = list(ALLOWED_GPUS)[:max_concurrent]

    while pending or active:
        # Reap finished
        for gpu in list(active.keys()):
            job = active[gpu]
            if not _alive(job["pid"]):
                print(f"[wave] DONE {job['name']} (gpu={gpu}, pid={job['pid']}, log={job['log']})", flush=True)
                del active[gpu]
                free_gpus.append(gpu)

        # Launch new if GPU free & RAM ok
        while pending and free_gpus:
            wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label="wave launcher")
            gpu = free_gpus.pop(0)
            spec = pending.pop(0)
            log_path = STUDY_DIR / "logs" / f"{spec['name']}.log"
            pid = launch_persistent(spec["name"], spec["cmd"], log_path, gpu_index=gpu)
            active[gpu] = {**spec, "pid": pid, "log": str(log_path)}
            print(f"[wave] START {spec['name']} (gpu={gpu}, pid={pid})", flush=True)

        if active:
            time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs-json", required=True)
    parser.add_argument("--max-concurrent", type=int, default=3)
    args = parser.parse_args()
    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    run_wave(jobs, max_concurrent=args.max_concurrent)


if __name__ == "__main__":
    main()
