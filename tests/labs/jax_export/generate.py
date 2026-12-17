import hashlib
from pathlib import Path

import jax
import numpy as np
from jax import export

# Use a synthetic filename so the portable artifact contains no local paths.
compiled = jax.jit(eval(compile("lambda x: x + x", "-", "eval")))
for dtype in (np.float32, np.int32, np.bool_):
    exported = export.export(compiled)(jax.ShapeDtypeStruct((2,), dtype))
    blob = exported.serialize()
    name = f"{dtype.__name__}.jax"
    Path(name).write_bytes(blob)
    child = exported.mlir_module_serialized
    print(jax.__version__, name, len(blob), hashlib.sha256(blob).hexdigest(), bytes(blob).index(child), len(child),
          export.deserialize(blob).in_avals, exported.calling_convention_version)
