"""Run one complete BeFS inside a managed CPU worker. The parent owns the GPU."""

from collections import OrderedDict
from dataclasses import asdict
from multiprocessing.connection import Connection
import os
import socket

from eval.algorithm.cyopt_ga import CyoptEncoding
from eval.algorithm.face_mutation import FaceMutationBeFS, POLICY_BEFS
from eval.config import derive_seed
from eval.rollout import run_rollout
from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection
from reward_functions import get_objective, get_reward


class _WorkerGeometry:
    # The whole episode already runs in a supervised geometry worker.
    @staticmethod
    def imap(function, requests, chunksize=1):
        return map(function, requests)


class _RemotePolicy:
    def __init__(self, connection):
        self.connection = connection

    def position_logits(self, state, faces):
        self.connection.send((state, faces))
        return self.connection.recv()


_polytopes = OrderedDict()


def run_face_episode(task):
    row = task["row"]
    key = (row["source_id"], task["seed"], task["max_points"], task["samples"])
    if key not in _polytopes:
        if len(_polytopes) >= 4:
            _, (_, old_engine, _, _) = _polytopes.popitem(last=False)
            old_engine.close()
        geometry = _WorkerGeometry()
        collection = build_cy_rollout_collection([row], include_points_interior_to_facets=False,
                                                 neighbor_mode="two_neighbors", transition_pool=geometry,
                                                 include_two_face_metadata=True)
        starts = collection.initial_states
        encoding = CyoptEncoding(starts, seed=derive_seed(task["seed"], "cyopt_encoding", row["polytope_index"]),
                                 max_points=task["max_points"], samples=task["samples"])
        reward = get_reward("max_kcup")
        engine = CYRandomRolloutEngine(collection=collection, include_points_interior_to_facets=False,
                                       neighbor_mode="two_neighbors", reward_function=reward,
                                       cache_budget_bytes=task["cache_bytes"], history_path=":memory:")
        _polytopes[key] = starts, engine, encoding, get_objective("max_kcup", reward=reward)
    _polytopes.move_to_end(key)
    starts, engine, encoding, objective = _polytopes[key]
    decisions = []
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(task["socket"])
        with Connection(sock.detach()) as channel:
            algorithm = FaceMutationBeFS(name=POLICY_BEFS, mutations_per_parent=task["mutations"],
                                         encoding=encoding, policy=_RemotePolicy(channel), decisions=decisions)
            result = run_rollout(starts[task["start"]], algorithm, engine, objective_function=objective,
                                 objective_goal="max", objective_budget=task["budget"], seed=task["episode_seed"],
                                 start_index=task["start"])
    metrics = dict(**asdict(result), env=task["env"], source_id=row["source_id"], pid=os.getpid(),
                   codebook_sha256=encoding.metadata["codebook_sha256"])
    return metrics, decisions
