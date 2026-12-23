"""PDL2/PDL3 packages of the two sample models, written by ESP-DL's own packer.

``python -B make_samples.py tests/data/espdl /path/to/pack_espdl_models.py``
"""

import importlib.util
import sys
from pathlib import Path

data = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("pack_espdl_models", sys.argv[2])
packer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packer)
models = [str(data / "gemm_c.espdl"), str(data / "gemm_p4.espdl")]
packer.pack_models(models, out_file=str(data / "pdl2.espdl"))
packer.pack_models(models, out_file=str(data / "pdl3.espdl"), pack_format="PDL3", package_version="v1.0")
