"""Register the Darknet view commands (view, cfg) and the layer table (layers)."""

from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_darknet(subparsers: Any) -> None:
    darknet = register_format(subparsers, "darknet")
    layers = darknet.add_parser("layers", help="layer table: shapes, offsets, bytes, present/partial/missing")
    layers.add_argument("--cfg", default=None, help="network description (default: a group member or <stem>.cfg)")
    layers.add_argument("path")
    layers.set_defaults(func=darknet_layers)


def darknet_layers(args: Any) -> None:
    from thirdparty.pparse.utils import activate_logging
    from thirdparty.pparse.view.darknet import Darknet

    activate_logging(args)
    obj = Darknet(cfg=args.cfg).open_fpath(args.path)
    obj.print_errors()
    try:
        for layer in obj.layers():
            print(
                f"{layer['index']:4d} {layer['type']:<14} {str(layer['in']):<18} -> {str(layer['out']):<18} "
                f"@{layer['offset']:<10} {layer['nbytes']:<10} {layer['status']}"
            )
        print(obj.status())
    except Exception as error:  # a partial parse may have no layers
        print(error)
