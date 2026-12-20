"""Re-decode each supplied start without the identity shortcut and check the oracle inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import cpu_pyg  # noqa: F401

from core.cytools_config import configure_cytools
from data.cy.generate_diverse_starts import two_face_hash, two_face_parts
from eval.algorithm.cyopt_ga import CyoptEncoding
from eval.config import derive_seed
from mdp.cy_geometry_worker import _triangulate
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
from mdp.cy_state_record import canonical_simplices
from reward_functions.max_lightest_axion_f import _stretched_kcup_tip, lightest_axion_log_decay_constant
from reward_functions.min_mori_cap import mori_cap_target

STUDY = Path(__file__).resolve().parents[1]
SIZES = {25: 15, 30: 15, 35: 20, 50: 10}


def sample_path(h):
    split = "favorable_v1/test" if h < 35 else "favorable_large_v1/train"
    return Path("data/cy") / split / f"h11_{h}.samples.jsonl"


def sorted_rows(cy):
    rays = np.asarray(cy.mori_cone_cap(in_basis=True).rays())
    assert np.array_equal(rays, rays.astype(np.int64))
    return np.array(sorted(map(tuple, rays)), dtype="<i8")


def quantities(cy, key):
    tip = _stretched_kcup_tip(cy, key)
    volume = math.log(float(cy.compute_cy_volume(tip)))
    axion = lightest_axion_log_decay_constant(cy, tip)
    mori = int(mori_cap_target(cy, backend="mosek"))
    assert math.isfinite(volume) and math.isfinite(axion)
    return volume, axion, mori


def check_row(row, pool):
    h, p = row["h11"], row["polytope_index"]
    trimmed = {**row, "frst_list": row["frst_list"][:2]}
    collection = build_cy_rollout_collection(
        [trimmed], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
        transition_pool=pool, include_two_face_metadata=True,
    )
    starts = collection.initial_states
    assert len(starts) == 2
    seed = derive_seed(0, "cyopt_encoding", p)
    encoding = CyoptEncoding(starts, seed=seed, max_points=12, samples=1000)
    meta = encoding.metadata
    records = []
    for s, state in enumerate(starts):
        orig = _triangulate(encoding.polytope, state.configuration, canonical_simplices(state.simplices))
        dna = encoding.initial_dna[state.key]
        decoded = encoding.polytope.dna_to_frst(dna)
        assert decoded is not None and decoded.is_fine() and decoded.is_star()
        assert decoded.is_regular(backend="mosek") and encoding.polytope.triang_to_dna(decoded) == dna
        assert two_face_parts(orig) == two_face_parts(decoded)
        assert two_face_hash(two_face_parts(orig)) == row["start_metadata"][s]["two_face_hash"]
        different = canonical_simplices(orig.simplices()) != canonical_simplices(decoded.simplices())
        ca, cb = orig.get_cy(), decoded.get_cy()
        ra, rb = sorted_rows(ca), sorted_rows(cb)
        assert np.array_equal(ra, rb), (p, s, "generators")
        assert np.array_equal(ca.divisor_basis(), cb.divisor_basis()), (p, s, "basis")
        assert np.array_equal(ca.prime_toric_divisors(), cb.prime_toric_divisors())
        assert np.array_equal(ca.glsm_charge_matrix(include_origin=False), cb.glsm_charge_matrix(include_origin=False))
        ka, kb = (cy.intersection_numbers(in_basis=True, format="dok") for cy in (ca, cb))
        max_kappa = max([0.0] + [float(abs(ka.get(k, 0) - kb.get(k, 0))) for k in ka.keys() | kb.keys()])
        lv, ax, rays = quantities(ca, f"{h}-{p}-{s}-input")
        lvd, axd, raysd = quantities(cb, f"{h}-{p}-{s}-decoded")
        records.append(dict(
            start=s, state_key=state.key, dna=dna, different_full_frst=different,
            row_count=len(ra), rows_sha256=hashlib.sha256(ra.tobytes()).hexdigest(),
            identical_basis_generators_charges=True, max_kappa_diff=max_kappa,
            input_log_volume=lv, decoded_log_volume=lvd, input_log_axion=ax, decoded_log_axion=axd,
            input_rays=rays, decoded_rays=raysd,
        ))
    return dict(h=h, polytope_index=p, face_seed=seed, face_counts=meta["face_point_counts"],
                face_sizes=list(map(len, meta["face_triangulations"])),
                codebook_sha256=meta["codebook_sha256"], starts=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h", type=int, required=True, choices=SIZES)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    configure_cytools(worker=True)
    rows = load_cy_sample_rows(str(sample_path(args.h)), max_rows=args.max_rows or SIZES[args.h])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with create_transition_pool(num_workers=1) as pool:
        for row in rows:
            path = args.out_dir / f"h{args.h}_p{row['polytope_index']}.json"
            if path.exists():
                continue
            result = check_row(row, pool)
            path.write_text(json.dumps(result, indent=2) + "\n")
            print(path, "distinct representatives", sum(s["different_full_frst"] for s in result["starts"]), flush=True)


if __name__ == "__main__":
    main()
