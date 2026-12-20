"""Run matched search controls using the original rollout and geometry workers."""
from pathlib import Path
import sys

SWEEP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SWEEP / "icml_permutation_20261220" / "scripts"))
import cpu_pyg  # noqa: F401
sys.path.insert(0, str(SWEEP / "zero_shot_prior_20261124" / "scripts"))
from phase3_eval_befs import main

if __name__ == "__main__":
    main()
