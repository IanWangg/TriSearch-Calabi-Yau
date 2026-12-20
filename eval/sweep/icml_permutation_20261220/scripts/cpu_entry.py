"""CPU entry point for the original volume evaluator on hosts with an unavailable GPU driver."""
from pathlib import Path
import sys
import cpu_pyg  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zero_shot_prior_20261124" / "scripts"))
from phase3_eval_befs import main

if __name__ == "__main__":
    main()
