"""Prepare the fixed split, train, evaluate the final checkpoint, and summarize paired outcomes."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from eval.config import EvaluationSpec, derive_seed
from eval.setup import EvaluationSetup, save_eval_setup

SEED = 42
RESULTS = STUDY / "results"
CONFIGS = STUDY / "configs"
TRAIN = RESULTS / "training"
METHODS = ("face_mutation_befs", "face_policy_befs")
DATA = ROOT / "data/cy/favorable_v1"


def record_provenance():
    sources = ["scripts/train_face_policy_befs.py", "core/train_parallel_face_befs.py",
               "core/face_befs_worker.py", "models/face_selection_policy.py", "models/two_face_agent.py",
               "eval/algorithm/face_mutation.py", "eval/algorithm/cyopt_ga.py", "eval/rollout.py",
               "data/cy/favorable_v1/train/h11_15.samples.jsonl", "data/cy/favorable_v1/test/h11_25.samples.jsonl",
               "data/cy/favorable_v1/test/h11_30.samples.jsonl"]
    record = dict(git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=sys.version, sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                              for name in sources})
    payload = json.dumps(record, indent=2)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    (CONFIGS / f"source_manifest_{digest}.json").write_text(payload)


def select(path, n, seed):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))[:n]]


def prepare():
    record_provenance()
    training = select(DATA / "train/h11_15.samples.jsonl", 128, derive_seed(SEED, "train_selection"))
    (CONFIGS / "train.samples.jsonl").write_text("".join(json.dumps(row)+"\n" for row in training))
    seen_sources = {r["source_id"] for r in training}
    seen_vertices = {tuple(sorted(map(tuple, r["vertices"]))) for r in training}
    if len(seen_sources) != 128 or any(r["split"] != "train" for r in training):
        raise ValueError("Invalid training split")
    for h in (25, 30):
        selected = select(DATA / f"test/h11_{h}.samples.jsonl", 12, derive_seed(SEED, "held_out", h))
        spec = EvaluationSpec(12, h, 2, 100, seed=SEED, algorithms=METHODS,
                              face_policy_checkpoint=str(TRAIN / "latest.pth"), gpu_index=0,
                              runtime_cache_gb=1, memory_budget_gb=12)
        for row in selected:
            signature = tuple(sorted(map(tuple, row["vertices"])))
            if row["split"] != "test" or row["source_id"] in seen_sources or signature in seen_vertices:
                raise ValueError("Held-out polytope overlaps another selected polytope")
            if len({s["two_face_hash"] for s in row["start_metadata"]}) != 2:
                raise ValueError("Expected two distinct starting face triangulations")
            seen_sources.add(row["source_id"])
            seen_vertices.add(signature)
        setup = EvaluationSetup(selected, {"parameters": spec.setup_parameters(), "source": str(DATA / "test"),
                                            "selection": "fixed_without_replacement", "seed": SEED})
        save_eval_setup(setup, CONFIGS / f"h11_{h}_setup")
        (CONFIGS / f"h11_{h}.json").write_text(json.dumps(spec.to_dict(), indent=2))


def available_gib():
    with open("/proc/meminfo") as stream:
        return next(int(line.split()[1])/1024**2 for line in stream if line.startswith("MemAvailable:"))


def run(command, log, headroom):
    while available_gib() < 64 + headroom + 8:
        print(f"Waiting for RAM before {log}: {available_gib():.1f} GiB available", flush=True)
        time.sleep(30)
    with (STUDY / "logs" / log).open("a") as stream:
        proc = subprocess.Popen([sys.executable, *command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        minimum = available_gib()
        try:
            while proc.poll() is None:
                minimum = min(minimum, available_gib())
                if minimum < 72:
                    raise MemoryError(f"Host RAM headroom reached {minimum:.2f} GiB")
                time.sleep(1)
            if proc.returncode:
                raise RuntimeError(f"{log} exited with {proc.returncode}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
            with (STUDY / "logs/resources.jsonl").open("a") as audit:
                audit.write(json.dumps(dict(log=log, min_available_gib=minimum, returncode=proc.returncode))+"\n")


def verify_training():
    times, sources, starts, codebooks = [], set(), set(), {}
    queries = expansions = 0
    for iteration in range(1, 201):
        record = json.loads((TRAIN / "iterations" / f"{iteration:04d}.json").read_text())
        batch = record["episodes"]
        if (record["iteration"] != iteration or len(batch) != 32 or {e["env"] for e in batch} != set(range(32))
                or len({e["pid"] for e in batch}) != 32 or len({e["source_id"] for e in batch}) != 32):
            raise ValueError(f"Incomplete environment batch at iteration {iteration}")
        if not math.isfinite(record["gradient_norm"]):
            raise ValueError(f"Invalid policy update at iteration {iteration}")
        times.append(record["seconds"])
        for episode in batch:
            source = episode["source_id"]
            digest = episode["codebook_sha256"]
            if (codebooks.setdefault(source, digest) != digest or episode["algorithm"] != METHODS[1]
                    or episode["objective_budget"] != 100 or not 0 <= episode["objective_queries"] <= 100
                    or not 0 < episode["initial_objective"] <= episode["best_objective"]):
                raise ValueError(f"Inconsistent search at iteration {iteration}, env {episode['env']}")
            sources.add(source)
            starts.add((source, episode["start_index"]))
            queries += episode["objective_queries"]
            expansions += episode["expansion_count"]
    result = dict(iterations=200, parallel_envs=32, episodes=6400, polytopes=len(sources), starts=len(starts),
                  objective_queries=queries, frontier_expansions=expansions, iteration_seconds=sum(times),
                  checkpoint_sha256=hashlib.sha256((TRAIN / "latest.pth").read_bytes()).hexdigest())
    (RESULTS / "training_summary.json").write_text(json.dumps(result, indent=2))
    return result


def summarize():
    trained = verify_training()
    pairs = []
    for h in (25, 30):
        directory = RESULTS / f"h11_{h}"
        used = json.loads((directory / "config.json").read_text())["face_policy"]["checkpoint_sha256"]
        if used != trained["checkpoint_sha256"]:
            raise ValueError(f"h11={h} evaluation used a different checkpoint")
        from eval.results.plotting import read_comparison
        comparison = read_comparison(directory)
        rows = [json.loads(line) for line in (CONFIGS / f"h11_{h}_setup/samples.jsonl").read_text().splitlines()]
        for row in rows:
            for start in range(2):
                idx = row["polytope_index"]
                base, learned = [comparison.rollouts[name, idx, start] for name in METHODS]
                if any(r["objective_budget"] != 100 or not 0 <= r["objective_queries"] <= 100
                       for r in (base, learned)):
                    raise ValueError(f"Unexpected query budget at h11={h}, polytope={idx}, start={start}")
                b, p = [float(comparison.curves[name, idx, start][-1]) for name in METHODS]
                pairs.append(dict(h11=h, polytope=idx, start=start, source=row["source_id"],
                                  baseline_queries=base["objective_queries"], policy_queries=learned["objective_queries"],
                                  baseline=b, policy=p, delta_log=math.log(p)-math.log(b)))
    with (RESULTS / "paired.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    rng = np.random.default_rng(derive_seed(SEED, "cluster_bootstrap"))
    boot, report = [], {}
    for h in (25, 30):
        deltas = np.array([r["delta_log"] for r in pairs if r["h11"] == h]).reshape(12, 2)
        means = deltas.mean(axis=1)
        samples = rng.choice(means, size=(10000, len(means)), replace=True).mean(axis=1)
        boot.append(samples)
        report[str(h)] = dict(mean=float(means.mean()), ci95=np.quantile(samples,[.025,.975]).tolist(),
                              geometric_mean_ratio=float(np.exp(means.mean())), wins=int((deltas>1e-8).sum()),
                              ties=int((abs(deltas)<=1e-8).sum()), losses=int((deltas < -1e-8).sum()))
    deltas = np.array([r["delta_log"] for r in pairs])
    report["overall"] = dict(pairs=len(pairs), polytopes=24, mean=float(deltas.mean()),
                             geometric_mean_ratio=float(np.exp(deltas.mean())),
                             ci95=np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist(),
                             wins=int((deltas>1e-8).sum()), ties=int((abs(deltas)<=1e-8).sum()),
                             losses=int((deltas < -1e-8).sum()))
    (RESULTS / "paired_summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report), flush=True)


def main():
    for path in (CONFIGS, RESULTS, STUDY / "logs"):
        path.mkdir(parents=True, exist_ok=True)
    prepare()
    command = ["scripts/train_face_policy_befs.py", "--dataset_path", str(CONFIGS / "train.samples.jsonl"),
               "--output_dir", str(TRAIN), "--num_envs", "32", "--iterations", "200", "--objective_budget", "100",
               "--seed", str(SEED), "--gpu_index", "0", "--cpu_count", "24", "--memory_budget_gb", "48",
               "--reserve_ram_gb", "72", "--runtime_cache_gb", "8"]
    if TRAIN.exists():
        command.append("--resume")
    run(command, "train.log", 48)
    if len(list((TRAIN / "iterations").glob("*.json"))) != 200:
        raise RuntimeError("Missing training iterations")
    for h in (25, 30):
        directory = RESULTS / f"h11_{h}"
        if (directory / "summary.json").is_file():
            continue
        if directory.exists():
            directory.rename(directory.with_name(f"{directory.name}_partial_{time.time_ns()}"))
        run(["scripts/eval_cy.py", "--setup_path", str(CONFIGS / f"h11_{h}_setup"), "--config",
             str(CONFIGS / f"h11_{h}.json"), "--output_dir", str(directory), "--plot_results"],
            f"h11_{h}.log", 12)
    summarize()


if __name__ == "__main__":
    main()
