"""Set the same CPU-only PyG import policy in the parent and spawned workers."""
import cpu_pyg  # noqa: F401
from eval_befs import main

if __name__ == "__main__":
    main()
