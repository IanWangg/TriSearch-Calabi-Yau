"""On-policy Monte Carlo actor-critic on complete face-mutation BeFS searches."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from core.cy_checkpointing import save_policy_checkpoint
from core.cy_managed_runtime import managed_rollout_runtime
from core.cy_runtime_utils import resolve_training_device, set_seeds
from eval.algorithm.cyopt_ga import CyoptEncoding
from eval.algorithm.face_mutation import FaceMutationBeFS, POLICY_BEFS
from eval.config import derive_seed
from eval.rollout import run_rollout
from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
from models.face_selection_policy import FaceSelectionPolicy
from reward_functions import get_objective, get_reward


def update_policy(model, optimizer, decisions, best_objective):
    """Replay one encoder graph at a time, then take one update for the entire search."""
    if not decisions:
        return 0.0
    optimizer.zero_grad(set_to_none=True)
    for decision in decisions:
        logits, value = model(decision.state, decision.position_faces)
        # Gamma = 1: the sum of future record improvements telescopes exactly.
        target = math.log(best_objective) - math.log(decision.best_before)
        advantage = target - value
        log_prob = logits.log_softmax(0).dot(logits.new_tensor(decision.draw_counts))
        for position, bias in decision.fallback_draws:
            log_prob = log_prob + (logits + logits.new_tensor(bias)).log_softmax(0)[position]
        actor_loss = -log_prob * advantage.detach()
        critic_loss = 0.5 * advantage.square() / len(decisions)
        (actor_loss + critic_loss).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def train(args):
    set_seeds(args.seed)
    torch.set_num_threads(1)
    device = resolve_training_device(gpu_index=args.gpu_index, force_cpu=args.force_cpu)
    model = FaceSelectionPolicy(hidden_channels=args.hidden_channels, num_layers=args.num_layers, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    output = Path(args.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps({**vars(args), "device": str(device)}, indent=2))
    rows = load_cy_sample_rows(args.dataset_path, max_rows=args.max_polytopes)
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)
    episode = 0
    with managed_rollout_runtime(args, create_transition_pool) as (pool, cache_bytes, register), (
        output / "episodes.jsonl"
    ).open("w", encoding="utf-8") as log:
        collection = build_cy_rollout_collection(rows, include_points_interior_to_facets=False,
                                                 neighbor_mode="two_neighbors", transition_pool=pool,
                                                 include_two_face_metadata=True)
        engine = CYRandomRolloutEngine(collection=collection, include_points_interior_to_facets=False,
                                       neighbor_mode="two_neighbors", reward_function=reward,
                                       cache_budget_bytes=cache_bytes, history_path=str(output / "states.sqlite3"))
        register(engine)
        groups = {}
        for state in collection.initial_states:
            groups.setdefault(state.point_config_index, []).append(state)
        for epoch in range(args.epochs):
            order = np.random.default_rng(derive_seed(args.seed, "order", epoch))
            for index in order.permutation(sorted(groups)).tolist():
                starts = groups[index]
                encoding = CyoptEncoding(starts, seed=derive_seed(args.seed, "cyopt_encoding", index),
                                         max_points=args.ga_face_max_points, samples=args.ga_face_samples)
                for start_index in order.permutation(len(starts)).tolist():
                    decisions = []
                    algorithm = FaceMutationBeFS(name=POLICY_BEFS, mutations_per_parent=args.mutations_per_parent,
                                                 encoding=encoding, policy=model, decisions=decisions)
                    seed = derive_seed(args.seed, "face_training", epoch, index, start_index)
                    result = run_rollout(starts[start_index], algorithm, engine, objective_function=objective,
                                         objective_goal="max", objective_budget=args.objective_budget,
                                         seed=seed, start_index=start_index)
                    gradient_norm = update_policy(model, optimizer, decisions, result.best_objective)
                    episode += 1
                    record = dict(episode=episode, epoch=epoch, polytope_index=index, start_index=start_index,
                                  seed=seed, codebook_sha256=encoding.metadata["codebook_sha256"],
                                  initial_objective=result.initial_objective, best_objective=result.best_objective,
                                  log_gain=math.log(result.best_objective) - math.log(result.initial_objective),
                                  objective_queries=result.objective_queries, expansions=result.expansion_count,
                                  termination_reason=result.termination_reason, gradient_norm=gradient_norm)
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    save_policy_checkpoint(model, str(output / "latest.pth"))
                    print(f"episode={episode} polytope={index} start={start_index} "
                          f"queries={result.objective_queries} best_log_gain={record['log_gain']:.4f}", flush=True)
                    if args.max_episodes is not None and episode >= args.max_episodes:
                        return
