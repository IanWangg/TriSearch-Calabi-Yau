"""Evaluate the saved 200-update policy and uniform BeFS on the original starts."""

from collections import deque
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_study import CONFIGS, METHODS, RESULTS, ROOT, STUDY, available_gib
from eval.config import EvaluationSpec
from eval.setup import EvaluationSetup, load_eval_setup, save_eval_setup

OUT = RESULTS / "budget_1000"
INPUT = CONFIGS / "budget_1000"
LOG = STUDY / "logs" / "budget_1000"
GPU = "GPU-d3b7ae6d-d43c-b563-d732-ce4c3fda17d0"
CHECKPOINT = RESULTS / "training" / "latest.pth"
CHECKPOINT_SHA = "42524ed97575e0756f0b0afc8cc56c007a9a43737a2be4ea9717fa6917f76e03"


def prepare():
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Checkpoint differs from iteration 200")
    jobs = []
    for h in (30, 25):
        parent = load_eval_setup(CONFIGS / f"h11_{h}_setup")
        original = json.loads((RESULTS / f"h11_{h}" / "config.json").read_text())
        if original["setup_id"] != parent.setup_id or original["face_policy"]["checkpoint_sha256"] != CHECKPOINT_SHA:
            raise ValueError(f"Original inputs changed for h11={h}")
        parent_spec = EvaluationSpec(**original["spec"])
        parent.validate(parent_spec)
        if len(parent.rows) != 12 or parent_spec.num_starts != 2 or tuple(parent_spec.algorithms) != METHODS:
            raise ValueError("Unexpected original evaluation")
        spec = replace(parent_spec, num_polytopes=1, objective_budget=1000, memory_budget_gb=4)
        config = INPUT / f"h11_{h}.json"
        config.write_text(json.dumps(spec.to_dict(), indent=2) + "\n")
        for row in parent.rows:
            poly = row["polytope_index"]
            setup = EvaluationSetup([row], dict(parameters=spec.setup_parameters(), original_setup_id=parent.setup_id))
            path = save_eval_setup(setup, INPUT / f"poly_{poly}")
            jobs.append((h, poly, config, path))
    return jobs


def run():
    for path in (OUT, INPUT, LOG):
        path.mkdir(parents=True, exist_ok=True)
    lock = (LOG / "launcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = prepare()
    queues = {name: deque(j for j in jobs if not (OUT / f"poly_{j[1]}" / name / "summary.json").exists())
              for name in METHODS}
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 24:
        raise ValueError("Launch on 24 CPUs; one single-threaded process tree per slot")
    running = {}
    minimum = available_gib()
    started = time.monotonic()
    last_report = -60
    try:
        while running or any(queues.values()):
            free = available_gib()
            minimum = min(minimum, free)
            if free < 72:
                raise MemoryError(f"Host available RAM reached {free:.2f} GiB")
            for slot, proc in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[slot]
                if code:
                    raise RuntimeError(f"Exit {code} from {proc.args}")
            # Account for 4 GiB per tree, including processes still starting.
            if free > 72 + 4 * (len(running) + 1):
                for slot, cpu in enumerate(cpus):
                    method = METHODS[slot % 2]
                    if slot in running or not queues[method]:
                        continue
                    h, poly, config, setup = queues[method].popleft()
                    directory = OUT / f"poly_{poly}" / method
                    if directory.exists():
                        directory.rename(directory.with_name(f"{method}_partial_{time.time_ns()}"))
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU if method == METHODS[1] else "",
                           "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                           "NUMEXPR_NUM_THREADS":"1", "PYTHONUNBUFFERED":"1"}
                    cmd = ["taskset", "-c", str(cpu), sys.executable, "scripts/eval_cy.py", "--config", str(config),
                           "--setup_path", str(setup), "--algorithms", method, "--output_dir", str(directory)]
                    with (LOG / f"poly_{poly}_{method}.log").open("a") as log:
                        running[slot] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                                         stderr=subprocess.STDOUT, start_new_session=True)
                    break
            elapsed = time.monotonic() - started
            if elapsed - last_report >= 60:
                last_report = elapsed
                complete = sum((OUT / f"poly_{j[1]}" / name / "summary.json").exists()
                               for j in jobs for name in METHODS)
                print(f"{complete}/48 method/polytope jobs complete, {len(running)} active, "
                      f"{free:.1f} GiB available", flush=True)
            time.sleep(1)
    finally:
        for proc in running.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in running.values():
            proc.wait()
        with (LOG / "resources.jsonl").open("a") as audit:
            audit.write(json.dumps(dict(min_available_gib=minimum, cpus=cpus, gpu_uuid=GPU,
                                        elapsed_seconds=time.monotonic()-started)) + "\n")
        lock.close()


if __name__ == "__main__":
    run()
