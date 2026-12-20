"""Count post-initialization labels and training epoch times in the archived logs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
VOLUME = STUDY.parent / "zero_shot_prior_20261124"
MULTI = STUDY.parent / "multi_objective_prior_20261129"


def collection(data, split, phase, budget):
    counts = defaultdict(Counter)
    for path in sorted((data / f"trajectories_r{phase}").glob(f"{split}_h11_*.jsonl")):
        with path.open() as stream:
            for row in map(json.loads, stream):
                if not row["feasible"]:
                    continue
                assert math.isfinite(row.get("lnV", row.get("utility")))
                key = (row["h11"], row["polytope_index"], row["start_index"])
                counts[key]["initial" if row["generation_index"] == -1 else "query"] += 1
    assert counts and all(value == {"initial": 1, "query": budget} for value in counts.values())
    return {"polytopes": len({key[:2] for key in counts}), "starts": len(counts),
            "post_initial_labels": sum(value["query"] for value in counts.values()),
            "labels": sum(sum(value.values()) for value in counts.values())}


def fit_times(source, target):
    fits = []
    for phase in (1, 2):
        folder = Path(f"phase{2 * phase}") if source == VOLUME else Path(target) / f"r{phase}"
        for seed in range(3):
            stem = f"r{phase}_v2_s{seed}"
            data = json.loads((source / "results" / folder / f"{stem}.json").read_text())
            checkpoint = source / "checkpoints" / folder / f"{stem}.pt"
            digest = sha256(checkpoint.read_bytes()).hexdigest()
            assert digest == data["ckpt_sha256"] and data["seed"] == seed
            times = [e["sec"] for e in data["history"]]
            assert all(math.isfinite(t) and t > 0 for t in times) and 1 <= len(times) <= 35
            fits.append(dict(round=phase, seed=seed, epochs=len(times), sha256=digest,
                             best_epoch=data["best_epoch"], seconds=round(sum(times), 2)))
    return fits


def main():
    report = {}
    for name, target, source in (("volume", "", VOLUME), ("axion", "max_lightest_axion_f", MULTI),
                                 ("mori", "min_mori_cap", MULTI)):
        data = source / "data" / target
        r1 = collection(data, "train", 1, 150)
        r2 = collection(data, "train", 2, 250)
        dev = collection(data, "dev", 1, 150)
        fits = fit_times(source, target)
        # This illustration counts logical labels. Solves may be cached and vary in cost.
        labels = r1["post_initial_labels"] + r2["post_initial_labels"] + dev["post_initial_labels"]
        saved = 250 if name == "mori" else 500
        hours = sum(x["seconds"] for x in fits) / 3600
        report[name] = dict(train_r1=r1, train_r2=r2, dev=dev, fits=fits, epoch_hours=hours,
                            train_dev_post_initial_labels=labels, assumed_saving_per_start=saved,
                            equal_cost_break_even_starts=math.ceil(labels / saved))
        print(f"{name:6} {labels:,} labels, {hours:.3f} epoch hours, {math.ceil(labels / saved)} starts")
    out = STUDY / "results" / "analysis"
    out.mkdir(exist_ok=True, parents=True)
    (out / "training_budget.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
