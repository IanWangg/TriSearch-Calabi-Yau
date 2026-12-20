"""Rank a single-face edit by the reduction in locally flippable edges."""
import numpy as np
from core.two_face_geometry_v2 import StateV2Builder


class LocalFlipScore:
    def __init__(self):
        self.builder = StateV2Builder()

    def score_single_face_mutations(self, configuration, parent_restrictions, mutations,
                                    extra_restrictions=None):
        if extra_restrictions:
            raise ValueError("Only single-face edits are supported")
        static = self.builder.get_static_from_configuration(configuration)
        ids = static.label_to_point

        def count(face, triangles):
            local = tuple(sorted(tuple(sorted(ids[int(x)] for x in t)) for t in triangles))
            geom = self.builder.get_face_geom(configuration, static, face, local)
            # Each flippable interior diagonal is counted at both endpoints.
            return int(geom.point_flip_edges.sum()) // 2

        old = {face: count(face, parent_restrictions[face][1]) for face in {f for f, _ in mutations}}
        scores = np.asarray([old[f] - count(f, t) for f, t in mutations], dtype=np.float64)
        return scores, np.zeros_like(scores), None
