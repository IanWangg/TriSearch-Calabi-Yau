"""Limit PyG import-time hardware detection to MKL when CPU_ONLY_PYG=1."""
from unittest.mock import patch
import torch
import os
if os.environ.get("CPU_ONLY_PYG") == "1":
    # PyG probes MKL via torch.__config__.show(), which also opens the CUDA driver.
    mkl = "ON" if torch.backends.mkl.is_available() else "OFF"
    with patch.object(torch.__config__, "show", return_value=f"USE_MKL={mkl}"):
        import torch_geometric
