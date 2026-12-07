"""Phase 3: Measure within-face vs cross-face delta_emb cosine similarity for trained R2 surrogates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.algorithm.cyopt_ga import CyoptEncoding  # noqa: E402
from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, _draw_uniform_single_face_pool  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows  # noqa: E402
from mdp.cy_state_record import canonical_simplices, two_face_restrictions  # noqa: E402
from obj_common import STUDY_DIR, dataset_path_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", required=True)
    parser.add_argument("--h11", type=int, default=30)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--max-polys", type=int, default=5)
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)

    ckpt_dir = STUDY_DIR / "checkpoints" / args.objective / "r2"
    ckpts = [ckpt_dir / f"r2_v2_s{s}.pt" for s in (0, 1, 2)]
    scorer = SurrogateEnsembleScorer(ckpts, device=f"cuda:{args.gpu}")

    rows = load_cy_sample_rows(str(dataset_path_for(args.split, args.h11)), max_rows=args.max_polys)
    within_sims, cross_sims = [], []
    rng = np.random.default_rng(args.seed)

    with create_transition_pool(num_workers=1) as pool:
        for r in rows:
            p_idx = int(r["polytope_index"])
            col = build_cy_rollout_collection(
                [{**r, "frst_list": r["frst_list"][:1]}],
                include_points_interior_to_facets=False,
                neighbor_mode="two_neighbors",
                transition_pool=pool,
                include_two_face_metadata=True,
            )
            st = col.initial_states[0]
            enc = CyoptEncoding([st], seed=derive_seed(args.seed, "cyopt_encoding", p_idx), max_points=12, samples=1000)
            if not enc.bounds:
                continue
            codebook = enc.metadata["face_triangulations"]
            interesting = [f for f, e in enumerate(codebook) if len(e) > 1]
            face_labels = [tuple(sorted(int(v) for v in f.labels)) for f in enc.polytope.faces(2)]
            canon_faces = canonical_simplices(st.configuration.two_face_labels)
            canon_idx = {lbl: i for i, lbl in enumerate(canon_faces)}
            pos_to_canon = [canon_idx[face_labels[f]] for f in interesting]
            cb_canon = [
                tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in codebook[f])
                for f in interesting
            ]
            parent_dna = tuple(enc.initial_dna[st.key])
            parent_rest = two_face_restrictions(st.configuration, st.simplices)
            draws = _draw_uniform_single_face_pool(parent_dna, enc.bounds, {parent_dna}, args.pool_size, rng)
            muts, faces = [], []
            for pos, val, _dna in draws:
                c_idx = pos_to_canon[pos]
                muts.append((c_idx, cb_canon[pos][val]))
                faces.append(c_idx)
            _, _, _, delta_emb = scorer.score_single_face_mutations(
                st.configuration, parent_rest, muts, return_delta_emb=True,
            )
            cos_mat = delta_emb @ delta_emb.T
            n = len(faces)
            f_arr = np.asarray(faces)
            iu, ju = np.triu_indices(n, k=1)
            same = f_arr[iu] == f_arr[ju]
            if same.any():
                within_sims.extend(cos_mat[iu[same], ju[same]].tolist())
            if (~same).any():
                cross_sims.extend(cos_mat[iu[~same], ju[~same]].tolist())

    out = {
        "objective": args.objective,
        "h11": args.h11,
        "split": args.split,
        "within_face_cos_mean": float(np.mean(within_sims)),
        "within_face_cos_p25": float(np.percentile(within_sims, 25)),
        "within_face_cos_p75": float(np.percentile(within_sims, 75)),
        "cross_face_cos_mean": float(np.mean(cross_sims)),
        "cross_face_cos_p25": float(np.percentile(cross_sims, 25)),
        "cross_face_cos_p75": float(np.percentile(cross_sims, 75)),
    }
    out_dir = STUDY_DIR / "results" / args.objective
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"dpp_geometry_h{args.h11}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
