"""Update panel (c) with the same two extrapolation scales used in the volume table."""
import json
import sys

import numpy as np

from paired_search import collect, STUDY, VOLUME

sys.path.insert(0, str(VOLUME.parent / "scripts"))
import plot_design_diagnostics as plots


if __name__ == "__main__":
    grouped, _, _, _ = collect(check_only=True)
    differences = {}
    for q in (50, 100, 250, 500, 1000):
        differences[q] = np.concatenate([
            (grouped["volume", h]["dpp"][q] - grouped["volume", h]["top_16"][q]).mean(axis=1)
            for h in (35, 50)
        ])
        assert len(differences[q]) == 30
    stats = json.loads((VOLUME / "review_ablations" / "design_diagnostics.json").read_text())
    plots.IMAGES = STUDY / "plots"
    plots.IMAGES.mkdir(parents=True, exist_ok=True)
    plots.draw_batches(stats, paired_by_budget=differences, xlabel="Evaluations at $h=35,50$")
