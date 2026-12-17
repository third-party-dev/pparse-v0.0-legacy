# Hickle producer fixtures

Run `python generate.py v5.hkl` with Hickle 5.0.4, h5py 3.16.0 and
NumPy 1.26.4. Run the same script with Hickle 4.0.4 for v4.hkl.
The legacy v3 fixture uses the bundled 3.4.8 writer in Hickle 5.0.4:

```python
from importlib import import_module
import numpy
legacy = import_module("hickle.legacy_v3.hickle")
legacy.dump({"w": numpy.arange(6, dtype="float32").reshape(2, 3)}, "v3.hkl")
```

The writer emits a fallback payload for the local test class in v4/v5.
The oracle inspects metadata with h5py. Neither the parser nor the tests
deserialize fallback or type records.
