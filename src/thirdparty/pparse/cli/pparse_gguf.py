"""Register the GGUF view command and the tensor (tensors) and metadata (kv) listings."""

from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_gguf(subparsers: Any) -> None:
    gguf = register_format(subparsers, "gguf")
    tensors = gguf.add_parser("tensors", help="tensor table: name, type, shape, offset, bytes")
    tensors.add_argument("--all-shards", action="store_true", help="include the other shards of a split model")
    tensors.add_argument("path")
    tensors.set_defaults(func=gguf_tensors)
    kv = gguf.add_parser("kv", help="metadata keys, types and values")
    kv.add_argument("--full", action="store_true", help="print arrays and long strings in full")
    kv.add_argument("path")
    kv.set_defaults(func=gguf_kv)


def _open(args: Any) -> Any:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.gguf import Gguf

    activate_logging(args)
    obj = Gguf().open_fpath(args.path)
    obj.print_errors()
    return obj


def gguf_tensors(args: Any) -> None:
    obj = _open(args)
    for no, shard in (obj.shards() if args.all_shards else {0: obj}).items():
        for tensor in shard.tensors():
            offsets = tensor.get_offsets()
            where = "unknown size" if offsets is None else f"@{offsets[0]:<12} {tensor.nbytes:<12}"
            print(f"{f'{no}: ' if no else ''}{tensor.name:<48} {tensor.get_type():<8} {str(tensor.get_shape()):<24} {where}")
    if args.all_shards:
        print(obj.split_status())


def gguf_kv(args: Any) -> None:
    from thirdparty.pparse.lazy.gguf import meta

    obj = _open(args)
    types = obj._value()["metadata_types"]
    for key in obj.metadata():
        value = obj.kv(key)
        text = repr(value)
        if not args.full and len(text) > 100:
            size = f" ({len(value)} items)" if isinstance(value, list) else ""
            text = f"{text[:100]}...{size}"
        print(f"{key:<44} {meta.VALUE_TYPE_NAMES[types[key]]:<7} {text}")
