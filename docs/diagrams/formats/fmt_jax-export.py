"""JAX export layout. Source: docs/formats/FORMAT-jax-export.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "jax-export",
    "JAX exported function (jax.export serialized)",
    "A FlatBuffer describing a function's inputs, outputs and devices, holding the function itself as StableHLO MLIR bytecode.",
    facts=["FlatBuffer", "Little-endian", "Function body is MLIR bytecode", "No weights unless they are constants"],
)
f = d.file("exported.bin", [
    P(4, "meta", "tables", "name, shapes, devices"),
    P(1.2, "header", "count"),
    P(6, "nested", "StableHLO module", "MLIR bytecode"),
    P(4, "meta", "more tables", "platforms, effects"),
], ruler=["0", "260", "264", "719", "964"])
d.zoom(f, 0, "The Exported table (some fields)", [
    P(2.4, "meta", "version"),
    P(2.4, "meta", "function name"),
    P(3, "meta", "input shapes", "abstract values"),
    P(3, "meta", "output shapes"),
    P(2.4, "meta", "shardings"),
])
d.closing("Ruler offsets come from a small float32 sample; pparse hands the module bytes to its MLIR parser.")
d.save()
