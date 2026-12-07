"""Train a face-selection policy on full best-first searches of FRSTs."""

import argparse
import math
import os
from pathlib import Path
import signal
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", required=True, help="Training samples.jsonl containing FRST starts.")
    parser.add_argument("--output_dir", required=True, help="New directory for checkpoints and per-search metrics.")
    for name, default in (("epochs", 1), ("objective_budget", 100), ("mutations_per_parent", 16),
                          ("hidden_channels", 64), ("num_layers", 3), ("ga_face_max_points", 12),
                          ("ga_face_samples", 1000), ("cpu_count", 2)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--max_polytopes", type=int)
    parser.add_argument("--max_episodes", type=int)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--iterations", type=int, help="One synchronous update per complete batch of BeFS episodes.")
    parser.add_argument("--resume", action="store_true", help="Resume a synchronous run at its last complete update.")
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu_index", type=int, default=3)
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--memory_budget_gb", type=float, default=8.0, help="Managed process-tree RSS budget in GiB.")
    parser.add_argument("--runtime_cache_gb", type=float, default=0.5)
    parser.add_argument("--reserve_ram_gb", type=float, default=64.0, help="Host MemAvailable reserve in GiB.")
    args = parser.parse_args(argv)
    for name in ("epochs", "objective_budget", "mutations_per_parent", "hidden_channels", "num_layers",
                 "ga_face_max_points", "ga_face_samples", "cpu_count", "max_polytopes", "max_episodes",
                 "num_envs", "iterations"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name} must be positive.")
    if args.seed < 0 or args.gpu_index < 0:
        parser.error("--seed and --gpu_index must be nonnegative.")
    if args.iterations is None and (args.num_envs != 1 or args.resume):
        parser.error("Synchronous training requires --iterations.")
    if args.iterations is not None and (args.max_episodes is not None or args.epochs != 1):
        parser.error("--iterations already specifies the exact number of updates.")
    for name in ("learning_rate", "memory_budget_gb", "reserve_ram_gb", "runtime_cache_gb"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name in ("learning_rate", "memory_budget_gb") and not value):
            parser.error(f"Invalid --{name}.")

    def check_reserve():
        with open("/proc/meminfo", encoding="ascii") as stream:
            available = next(int(line.split()[1]) / 1024**2 for line in stream if line.startswith("MemAvailable:"))
        # Stop with a cushion for allocations between samples and worker cleanup.
        if available <= args.reserve_ram_gb + 2:
            raise MemoryError(f"Available RAM {available:.1f} GiB reached the reserve plus 2 GiB cushion.")
        return available

    args.memory_budget_gb = min(args.memory_budget_gb, check_reserve() - args.reserve_ram_gb - 2)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.cpu_count])
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    args.use_multiprocessing = False
    args.transition_num_workers = 1
    args.transition_mp_start_method = "spawn"
    stopped = threading.Event()

    def monitor_ram():
        while not stopped.wait(1.0):
            try:
                check_reserve()
            except (MemoryError, OSError) as exc:
                print(f"Stopping training: {exc}", file=sys.stderr, flush=True)
                # The managed guardian reaps geometry workers on owner exit.
                os.kill(os.getpid(), signal.SIGTERM)
                return

    monitor = threading.Thread(target=monitor_ram, daemon=True)
    monitor.start()
    try:
        if args.iterations is None:
            from core.train_face_policy_befs import train
        else:
            from core.train_parallel_face_befs import train_parallel as train

        train(args)
    finally:
        stopped.set()
        monitor.join()


if __name__ == "__main__":
    main()
