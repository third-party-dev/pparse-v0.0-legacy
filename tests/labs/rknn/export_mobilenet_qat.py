"""Rebuild the public QAT MobileNet and emit the compiler memory plan."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("rk3566", "rv1106"))
    parser.add_argument("source", type=Path, help="Rockchip's mobilenet_v1_1.0_224_quant.tflite")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    os.environ.setdefault("RKNN_LOG_LEVEL", "5")
    from rknn.api import RKNN

    compiler = RKNN(verbose=True)
    try:
        if compiler.config(mean_values=[128] * 3, std_values=[128] * 3, target_platform=args.target):
            raise RuntimeError("RKNN MobileNet configuration failed")
        if compiler.load_tflite(model=str(args.source.resolve())):
            raise RuntimeError("RKNN MobileNet TFLite import failed")
        if compiler.build(do_quantization=False):
            raise RuntimeError("RKNN MobileNet build failed")
        if compiler.export_rknn(str(args.output.resolve())):
            raise RuntimeError("RKNN MobileNet export failed")
    finally:
        compiler.release()


if __name__ == "__main__":
    main()
