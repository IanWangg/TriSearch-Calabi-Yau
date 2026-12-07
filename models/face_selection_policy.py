"""TriSearch two-face encoder with one categorical action per mutable face."""

import json
from pathlib import Path

import torch
from torch_geometric.data import Batch

from core.cy_checkpointing import find_latest_policy_checkpoint
from core.cy_runtime_utils import load_policy_checkpoint
from core.cy_two_face_data import create_two_face_data_from_state
from models.two_face_agent import TwoFaceEncoder


class FaceSelectionPolicy(TwoFaceEncoder):
    subcomplex_actor_type = "face_selection"
    actor_input_blocks = 2

    def __init__(self, *, hidden_channels=64, num_layers=3, device="cpu"):
        super().__init__(in_channels=4, hidden_channels=hidden_channels, out_channels=hidden_channels,
                         num_layers=num_layers, device=device)
        # The first search uses the uniform face distribution.
        torch.nn.init.zeros_(self.actor_mlp[-1].weight)
        torch.nn.init.zeros_(self.actor_mlp[-1].bias)

    def forward(self, state, position_faces):
        logits, values = self.forward_states([state], [position_faces])
        return logits[0], values[0]

    def forward_states(self, states, position_faces):
        observations = [create_two_face_data_from_state(state) for state in states]
        indices, offset = [], 0
        for observation, positions in zip(observations, position_faces, strict=True):
            indices.extend(offset + p for p in positions)
            offset += int(observation.num_faces)
        batch = Batch.from_data_list(observations).to(next(self.parameters()).device)
        _, _, faces, global_features, face_graph = self._encode(batch)
        logits = self.actor_mlp(torch.cat((faces[indices], global_features[face_graph[indices]]), dim=-1))
        return logits.flatten().split([len(positions) for positions in position_faces]), self.value_mlp(global_features).flatten()

    @torch.no_grad()
    def position_logits(self, state, position_faces):
        logits, _ = self(state, position_faces)
        return logits.double().cpu().numpy()

    @classmethod
    def load(cls, checkpoint, device):
        path = Path(checkpoint).expanduser().resolve()
        if path.is_dir():
            path = find_latest_policy_checkpoint(str(path))
        if path is None or not path.is_file():
            raise FileNotFoundError(f"No face policy checkpoint at {checkpoint}.")
        config = json.loads((path.parent / "model_config.json").read_text())
        if config.get("subcomplex_actor_type") != cls.subcomplex_actor_type:
            raise ValueError(f"Expected a face_selection checkpoint at {path}.")
        model = cls(hidden_channels=config["hidden_channels"], num_layers=config["num_layers"], device=device)
        load_policy_checkpoint(model, str(path), map_location=device)
        return model.eval(), path
