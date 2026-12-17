"""Write small MLIR bytecode (.mlirbc) samples and an oracle for each.

Lab-only. Uses the MLIR Python bindings bundled with CPU jaxlib; pparse never
imports them. See README.md in this directory.

usage: python3 -I generate.py OUTDIR
       python3 -I generate.py --fixtures DIR   (the unit-test fixtures)
"""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import export as jax_export
from jax._src.interpreters import mlir as jax_mlir
from jaxlib.mlir import ir

EMPTY = 'module {}'

FUNC = '''
module @tiny {
  func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.add %a, %b : tensor<2x3xf32>
    %1 = stablehlo.multiply %0, %b : tensor<2x3xf32>
    return %1 : tensor<2x3xf32>
  }
}
'''

DENSE = '''
module @dense {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %i = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
    %s = stablehlo.constant dense<7.0> : tensor<8xf32>
    %0 = stablehlo.add %a, %c : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
'''

# dense_resource blob: hex string, first 4 bytes = alignment (little endian).
RESOURCE = '''
module @res {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %w = stablehlo.constant dense_resource<weight0> : tensor<4xf32>
    %v = stablehlo.constant dense_resource<weight1> : tensor<2x2xf16>
    %0 = stablehlo.add %a, %w : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      weight0: "0x100000000000803F000000400000404000008040",
      weight1: "0x02000000003C004000420044"
    }
  }
#-}
'''

UNREGISTERED = '''
module {
  %0 = "foo.bar"() {k = 3 : i64, s = "hi"} : () -> tensor<1xi8>
  "foo.sink"(%0) ({
    ^bb0(%x: i32):
      "foo.yield"(%x) : (i32) -> ()
  }) : (tensor<1xi8>) -> ()
}
'''

LOCS = '''
module {
  func.func @f(%a: tensor<2xf32> loc("arg_a")) -> tensor<2xf32> {
    %0 = stablehlo.abs %a : tensor<2xf32> loc("model.py":10:4)
    %1 = stablehlo.negate %0 : tensor<2xf32> loc(fused["layer1", "model.py":11:2])
    return %1 : tensor<2xf32> loc(unknown)
  }
}
'''


def write(outdir, name, module, version=None):
    path = outdir / name
    with open(path, 'wb') as f:
        module.operation.write_bytecode(f, desired_version=version)
    data = path.read_bytes()
    return path, data


def oracle_for(ctx, data):
    mod = ir.Module.parse(data, context=ctx)
    ops = []

    def walk(op, depth):
        ops.append({
            'name': op.name,
            'depth': depth,
            'num_operands': len(op.operands),
            'num_results': len(op.results),
            'result_types': [str(r.type) for r in op.results],
            'num_regions': len(op.regions),
            'attributes': sorted(str(a) if isinstance(a, str) else a.name for a in op.attributes),
        })
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    walk(inner.operation, depth + 1)

    walk(mod.operation, 0)
    return {
        'ops': ops,
        'generic': mod.operation.get_asm(print_generic_op_form=True,
                                         enable_debug_info=True),
    }


VHLO = '''
module @jit_f attributes {mhlo.num_partitions = 1 : i32} {
  func.func public @main(%x: tensor<2x3xf32>, %y: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %1 = stablehlo.tanh %0 : tensor<2x4xf32>
    %c = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %2 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<f32>) -> tensor<2x4xf32>
    %3 = stablehlo.add %1, %2 : tensor<2x4xf32>
    return %3 : tensor<2x4xf32>
  }
}
'''

# Committed unit-test fixtures: (file, source text, bytecode version).
FIXTURES = [
    ('empty.v0.mlirbc', EMPTY, 0),
    ('func.v1.mlirbc', FUNC, 1),
    ('func.v4.mlirbc', FUNC, 4),
    ('func.v6.mlirbc', FUNC, 6),
    ('dense.v4.mlirbc', DENSE, 4),
    ('dense.v6.mlirbc', DENSE, 6),
    ('resource.v3.mlirbc', RESOURCE, 3),
    ('resource.v6.mlirbc', RESOURCE, 6),
    ('unregistered.v6.mlirbc', UNREGISTERED, 6),
    ('locs.v6.mlirbc', LOCS, 6),
]


def fixtures(outdir):
    """Write the unit-test fixtures. Location filenames are '-' (no paths)."""
    from jaxlib.mlir.dialects import stablehlo
    outdir.mkdir(parents=True, exist_ok=True)
    oracle = {}
    for name, text, version in FIXTURES:
        # A fresh context per fixture: MLIR renames resource keys that collide.
        ctx = jax_mlir.make_ir_context()
        ctx.allow_unregistered_dialects = True
        with ctx, ir.Location.unknown():
            module = ir.Module.parse(text)
            _, data = write(outdir, name, module, version)
        ctx = jax_mlir.make_ir_context()
        ctx.allow_unregistered_dialects = True
        with ctx, ir.Location.unknown():
            oracle[name] = oracle_for(ctx, data)
        oracle[name]['sha256'] = hashlib.sha256(data).hexdigest()
    # StableHLO portable artifact (VHLO), from text without debug locations.
    data = bytes(stablehlo.serialize_portable_artifact_str(
        VHLO, stablehlo.get_current_version()))
    (outdir / 'vhlo.mlirbc').write_bytes(data)
    oracle['vhlo.mlirbc'] = {'sha256': hashlib.sha256(data).hexdigest(),
                             'stablehlo': stablehlo.get_current_version()}
    (outdir / 'oracle.json').write_text(json.dumps(oracle, indent=1))


def main():
    if sys.argv[1] == '--fixtures':
        fixtures(Path(sys.argv[2]))
        return
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    ctx = jax_mlir.make_ir_context()
    ctx.allow_unregistered_dialects = True
    manifest = []
    with ctx, ir.Location.unknown():
        sources = {
            'empty': EMPTY,
            'func': FUNC,
            'dense': DENSE,
            'resource': RESOURCE,
            'unregistered': UNREGISTERED,
            'locs': LOCS,
        }
        for stem, text in sources.items():
            module = ir.Module.parse(text)
            (outdir / f'{stem}.mlir').write_text(text)
            for version in (None, 0, 1, 2, 3, 4, 5, 6):
                name = f'{stem}.v{"d" if version is None else version}.mlirbc'
                try:
                    path, data = write(outdir, name, module, version)
                except Exception as exc:  # writer refuses some versions
                    manifest.append({'file': name, 'error': str(exc)})
                    continue
                entry = {
                    'file': name,
                    'size': len(data),
                    'sha256': hashlib.sha256(data).hexdigest(),
                    'source': f'{stem}.mlir',
                    'desired_version': version,
                }
                manifest.append(entry)
                (outdir / (name + '.oracle.json')).write_text(
                    json.dumps(oracle_for(ctx, data), indent=1))

    # A StableHLO portable artifact (VHLO dialect, versioned) from jax.export.
    def f(x, y):
        return jnp.tanh(x @ y) + jnp.float32(0.5)

    exp = jax_export.export(jax.jit(f))(
        jax.ShapeDtypeStruct((2, 3), jnp.float32),
        jax.ShapeDtypeStruct((3, 4), jnp.float32))
    data = bytes(exp.mlir_module_serialized)
    name = 'jax_export.vhlo.mlirbc'
    (outdir / name).write_bytes(data)
    manifest.append({
        'file': name,
        'size': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
        'source': 'jax.export of tanh(x @ y) + 0.5, mlir_module_serialized',
        'calling_convention_version': exp.calling_convention_version,
    })
    (outdir / 'jax_export.serialize.bin').write_bytes(bytes(exp.serialize()))
    (outdir / 'manifest.json').write_text(json.dumps(
        {'jax': jax.__version__, 'samples': manifest}, indent=1))


if __name__ == '__main__':
    main()
