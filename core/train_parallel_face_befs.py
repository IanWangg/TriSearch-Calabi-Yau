"""Synchronous on-policy updates on independent, concurrently running BeFS environments."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
from multiprocessing.connection import Connection, wait
from pathlib import Path
import socket
import tempfile
import time

import numpy as np
import torch

from core.cy_checkpointing import save_policy_checkpoint
from core.cy_managed_runtime import managed_rollout_runtime
from core.cy_runtime_utils import resolve_training_device, set_seeds
from core.face_befs_worker import run_face_episode
from eval.config import derive_seed
from mdp.cy_rollout import create_transition_pool, load_cy_sample_rows
from models.face_selection_policy import FaceSelectionPolicy


def collect_batch(pool, executor, listener, model, tasks):
    future = executor.submit(pool.map, run_face_episode, tasks)
    connections = set()
    try:
        while not future.done():
            states, faces, callers = [], [], []
            for channel in wait([listener, *connections], timeout=0.05):
                if channel is listener:
                    sock, _ = listener.accept()
                    connections.add(Connection(sock.detach()))
                    continue
                try:
                    state, mutable = channel.recv()
                except EOFError:
                    connections.remove(channel)
                    channel.close()
                    continue
                states.append(state)
                faces.append(mutable)
                callers.append(channel)
            if states:
                with torch.no_grad():
                    logits, _ = model.forward_states(states, faces)
                    for channel, scores in zip(callers, logits, strict=True):
                        channel.send(scores.double().cpu().numpy())
        return future.result()
    finally:
        for channel in connections:
            channel.close()
        if not future.done():
            # Release a worker waiting for inference even if the GPU raises.
            pool.shutdown()


def update_batch(model, optimizer, episodes):
    optimizer.zero_grad(set_to_none=True)
    examples = []
    for metrics, decisions in episodes:
        best = math.log(metrics["best_objective"])
        examples.extend((decision, best - math.log(decision.best_before), len(decisions)) for decision in decisions)
    if not examples:
        raise RuntimeError("The entire environment batch has no face decisions.")
    for offset in range(0, len(examples), 16):
        chunk = examples[offset:offset + 16]
        logits, values = model.forward_states([d.state for d, _, _ in chunk],
                                              [d.position_faces for d, _, _ in chunk])
        losses = []
        for (decision, target, steps), scores, value in zip(chunk, logits, values, strict=True):
            advantage = target - value
            log_prob = scores.log_softmax(0).dot(scores.new_tensor(decision.draw_counts))
            for position, bias in decision.fallback_draws:
                log_prob = log_prob + (scores + scores.new_tensor(bias)).log_softmax(0)[position]
            losses.append(-log_prob * advantage.detach() + 0.5 * advantage.square() / steps)
        (torch.stack(losses).sum() / len(episodes)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def train_parallel(args):
    set_seeds(args.seed)
    torch.set_num_threads(1)
    device = resolve_training_device(gpu_index=args.gpu_index, force_cpu=args.force_cpu)
    if not args.force_cpu and device.type != "cuda":
        raise RuntimeError("Requested GPU training requires a visible CUDA device.")
    model = FaceSelectionPolicy(hidden_channels=args.hidden_channels, num_layers=args.num_layers, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rows = load_cy_sample_rows(args.dataset_path, max_rows=args.max_polytopes)
    num_envs = args.num_envs
    if len(rows) < num_envs or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Parallel training needs distinct source polytopes and at least one per environment.")
    shards = [rows[slot::num_envs] for slot in range(num_envs)]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=args.resume)
    history = output / "iterations"
    history.mkdir(exist_ok=args.resume)
    config = {k: v for k, v in vars(args).items() if k != "resume"}
    config.update(device=str(device), dataset_sha256=hashlib.sha256(Path(args.dataset_path).read_bytes()).hexdigest())
    start = 0
    if args.resume:
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError("Training configuration differs from the original run.")
        if (output / "training_state.pt").exists():
            saved = torch.load(output / "training_state.pt", map_location=device, weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start = saved["iteration"]
    else:
        (output / "config.json").write_text(json.dumps(config, indent=2))
    if start == args.iterations:
        save_policy_checkpoint(model, str(output / "latest.pth"))
        return
    args.use_multiprocessing = True
    args.transition_num_workers = num_envs
    args.transition_task_timeout_sec = 1800
    with ExitStack() as stack:
        pool, cache_bytes, _ = stack.enter_context(managed_rollout_runtime(args, create_transition_pool))
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        Path("runs").mkdir(exist_ok=True)
        ipc = stack.enter_context(tempfile.TemporaryDirectory(prefix="face_ipc_", dir="runs"))
        address = str(Path(ipc).resolve() / "policy")
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(address)
        listener.listen(num_envs * 2)
        for i in range(start, args.iterations):
            started = time.monotonic()
            tasks = []
            for env, shard in enumerate(shards):
                cycle, step = divmod(i, len(shard))
                order = np.random.default_rng(derive_seed(args.seed, "shard", env, cycle)).permutation(len(shard))
                row = shard[order[step]]
                count = len(row["frst_list"])
                start_order = np.random.default_rng(derive_seed(args.seed, "start", row["source_id"], cycle // count))
                start_index = int(start_order.permutation(count)[cycle % count])
                tasks.append(dict(env=env, row=row, start=start_index, seed=args.seed,
                                  episode_seed=derive_seed(args.seed, "train", i, env), socket=address,
                                  budget=args.objective_budget, mutations=args.mutations_per_parent,
                                  max_points=args.ga_face_max_points, samples=args.ga_face_samples,
                                  cache_bytes=cache_bytes // (num_envs * min(4, len(shard)))))
            episodes = collect_batch(pool, executor, listener, model, tasks)
            if len({metrics["pid"] for metrics, _ in episodes}) != num_envs:
                raise RuntimeError("Environment batch did not run in distinct workers.")
            grad_norm = update_batch(model, optimizer, episodes)
            records = [metrics for metrics, _ in episodes]
            mean_gain = np.mean([math.log(m["best_objective"]) - math.log(m["initial_objective"]) for m in records])
            record = dict(iteration=i+1, gradient_norm=grad_norm, mean_log_gain=float(mean_gain),
                          seconds=time.monotonic()-started, episodes=records)
            path = history / f"{i+1:04d}.json"
            path.with_suffix(".tmp").write_text(json.dumps(record, allow_nan=False))
            path.with_suffix(".tmp").replace(path)
            temporary = output / "training_state.tmp"
            torch.save(dict(iteration=i+1, model=model.state_dict(), optimizer=optimizer.state_dict()), temporary)
            temporary.replace(output / "training_state.pt")
            save_policy_checkpoint(model, str(output / "latest.pth"))
            print(f"iteration={i+1}/{args.iterations} envs={num_envs} mean_log_gain={mean_gain:.4f} "
                  f"seconds={record['seconds']:.1f}", flush=True)
