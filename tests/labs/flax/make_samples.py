"""Oracle: Flax msgpack state dicts and a small Orbax checkpoint. Lab-only (jax CPU, flax, orbax-checkpoint).

``python make_samples.py tests/data/flax``
"""

import json
import shutil
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import serialization

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)

state = {
    "params": {
        "dense": {"kernel": np.arange(6, dtype=np.float32).reshape(2, 3), "bias": np.array([1, 2, 3], np.float16)},
        "half": np.asarray(jnp.array([1.0, -2.0], dtype=jnp.bfloat16)),
        "z": np.array([1 + 2j], np.complex64),
    },
    "step": np.int32(7),
    "c": 3 + 4j,
    "name": "toy",
    "count": 5,
}
(out / "state.msgpack").write_bytes(serialization.to_bytes(state))

serialization.MAX_CHUNK_SIZE = 16
(out / "chunked.msgpack").write_bytes(serialization.msgpack_serialize({"big": np.arange(10, dtype=np.int32).reshape(2, 5)}))

orbax = out / "orbax"
shutil.rmtree(orbax, ignore_errors=True)
tree = {"params": {"kernel": jnp.arange(6, dtype=jnp.float32).reshape(2, 3), "bias": jnp.zeros(3, jnp.bfloat16)}, "step": 3}
with ocp.StandardCheckpointer() as checkpointer:
    checkpointer.save(orbax, tree)
(out / "oracle.json").write_text(
    json.dumps(
        dict(
            kernel=list(range(6)), chunked=list(range(10)),
            orbax={"params/kernel": ["float32", [2, 3]], "params/bias": ["bfloat16", [3]], "step": ["int64", []]},
        )
    )
)
