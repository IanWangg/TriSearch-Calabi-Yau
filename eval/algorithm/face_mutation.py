"""Best-first search over single-face mutations of the cyopt DNA."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import TYPE_CHECKING

import numpy as np

from mdp.cy_state_record import CyStateRecord, canonical_simplices

if TYPE_CHECKING:
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from models.face_selection_policy import FaceSelectionPolicy


UNIFORM_BEFS = "face_mutation_befs"
POLICY_BEFS = "face_policy_befs"


def _probabilities(logits):
    weights = np.exp(logits - np.max(logits))
    return weights / weights.sum()


def draw_mutations(parent, bounds, known, count, rng, logits=None):
    """Draw before querying geometry. Record model choices, including rejected duplicate draws."""
    children = []
    local = set()
    draws = np.zeros(len(bounds), dtype=int)
    fallback_draws = []
    probabilities = None if logits is None else _probabilities(logits)

    def add(position, entry):
        dna = parent[:position] + (entry,) + parent[position + 1:]
        if dna not in known and dna not in local:
            local.add(dna)
            children.append(dna)

    for _ in range(50 * count):
        position = (int(rng.integers(len(bounds))) if probabilities is None else
                    int(rng.choice(len(bounds), p=probabilities)))
        draws[position] += 1
        low, high = bounds[position]
        entry = int(rng.integers(low, high))
        add(position, entry + int(entry >= parent[position]))
        if len(children) == count:
            return children, draws, fallback_draws

    # Historical saturation fallback: uniform permutation of all mutations.
    # With a policy, weight each remaining move by its face's score, still
    # sampling uniformly among the unseen FRTs of the chosen face.
    pool = [(p, n) for p, (low, high) in enumerate(bounds)
            for n in range(low, high + 1) if n != parent[p]]
    if logits is None:
        for index in rng.permutation(len(pool)):
            add(*pool[index])
            if len(children) == count:
                break
    else:
        entries = [[] for _ in bounds]
        for p, n in pool:
            dna = parent[:p] + (n,) + parent[p + 1:]
            if dna not in known and dna not in local:
                entries[p].append(n)
        while len(children) < count and any(entries):
            sizes = np.array([len(options) for options in entries])
            bias = np.full(len(bounds), -np.inf)
            available = sizes > 0
            bias[available] = np.log(sizes[available])
            p = int(rng.choice(len(bounds), p=_probabilities(logits + bias)))
            fallback_draws.append((p, bias))
            add(p, entries[p].pop(int(rng.integers(sizes[p]))))
    return children, draws, fallback_draws


@dataclass
class FaceDecision:
    state: CyStateRecord
    position_faces: list[int]
    draw_counts: np.ndarray
    fallback_draws: list[tuple[int, np.ndarray]]
    best_before: float


@dataclass
class FaceMutationBeFS:
    name: str = UNIFORM_BEFS
    mutations_per_parent: int = 16
    encoding: CyoptEncoding | None = None
    policy: FaceSelectionPolicy | None = None
    decisions: list[FaceDecision] | None = None

    def run_population(self, context):
        if not context.remaining_budget:
            return "budget_exhausted"
        if self.mutations_per_parent < 1 or self.encoding is None:
            raise ValueError("Face mutation requires a prepared codebook and a positive proposal count.")
        if not self.encoding.bounds:
            return "dna_space_singleton"
        if (self.name == POLICY_BEFS or self.decisions is not None) and self.policy is None:
            raise ValueError("face_policy_befs requires a face-selection policy.")
        initial = context.initial
        parent_dna = tuple(self.encoding.initial_dna[initial.state.key])
        sign = -1 if context.goal == "max" else 1
        frontier = [(sign * initial.objective, 0, parent_dna, initial.state)]
        known = {parent_dna}
        sequence = generation = 0
        rng = np.random.default_rng(context.seed)
        if self.policy is not None:
            # DNA positions follow cyopt order. Encoder rows follow canonical ambient labels.
            labels_by_row = canonical_simplices(initial.state.configuration.two_face_labels)
            canonical = {labels: i for i, labels in enumerate(labels_by_row)}
            position_faces = [canonical[tuple(sorted(map(int, face.labels)))]
                              for face, entries in zip(self.encoding.polytope.faces(2),
                                                       self.encoding.metadata["face_triangulations"], strict=True)
                              if len(entries) > 1]
            if len(position_faces) != len(self.encoding.bounds):
                raise ValueError("Mutable codebook faces do not match DNA positions.")
        while frontier and context.remaining_budget:
            priority, _, parent_dna, state = heapq.heappop(frontier)
            logits = self.policy.position_logits(state, position_faces) if self.policy is not None else None
            children, draws, fallback = draw_mutations(
                parent_dna, self.encoding.bounds, known, self.mutations_per_parent, rng, logits)
            if not children:
                continue
            best_before = context.best_objective
            with context.generation(generation, parent_dna=list(parent_dna), parent_objective=sign * priority,
                                    mutations_drawn=len(children)):
                if context.remaining_budget >= len(children) and hasattr(context, "prefetch_decode_dnas"):
                    context.prefetch_decode_dnas(self.encoding, children)
                    if hasattr(context, "peek_decoded") and hasattr(context, "prefetch_candidates"):
                        ready = [cand for dna in children if (cand := context.peek_decoded(self.encoding, dna)) is not None]
                        if len(ready) > 1:
                            context.prefetch_candidates(ready)
                for dna in children:
                    known.add(dna)
                    candidate = context.materialize_candidate(self.encoding, dna)
                    if candidate is None:
                        context.reject(dna, "non_solid_cone")
                        continue
                    value = context.evaluate_candidate(candidate, dna=dna)
                    sequence += 1
                    heapq.heappush(frontier, (sign * value, sequence, dna, candidate))
                    if not context.remaining_budget:
                        break
            if self.decisions is not None:
                self.decisions.append(FaceDecision(state, position_faces, draws, fallback, best_before))
            generation += 1
        return "budget_exhausted" if not context.remaining_budget else "frontier_exhausted"
