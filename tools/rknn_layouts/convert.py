"""Convert the probes with rknn-toolkit2, inside its container only (yannt-jtxy):

    python3 convert.py PROBES_DIR OUT_DIR PLATFORM... [--part N/M]

For each platform it writes OUT_DIR/PLATFORM/NAME.rknn and a probes.json (with a part: probes.N.json) with ``rknn``, ``platform`` and
``toolkit`` added. F16 probes are built without quantization. INT8 probes are quantized by layer, so that a weight has one scale and one zero
point, which are in the file: the largest digit is at most 250, so each digit has a number of its own. A probe the toolkit refuses is listed
with its error. The toolkit is a generator here, never a dependency of ppnxt or yanntnxt, and what it writes stays in the scratch folder
(RKNN SDK License)."""

import json
import os
import sys


def convert(model, e, source, target, platform, scratch):
    config = {"target_platform": platform}
    if e["dtype"] == "int8":
        config.update(quantized_dtype="w8a8", quantized_method="layer")
    if model.config(**config) != 0:
        raise RuntimeError("config failed")
    if model.load_onnx(source) != 0:
        raise RuntimeError("load_onnx failed")
    dataset = None
    if e["dtype"] == "int8":
        import numpy as np

        dataset = os.path.join(scratch, "dataset.txt")
        np.save(os.path.join(scratch, "input.npy"), np.random.default_rng(1).random(e["input"], dtype=np.float32))
        with open(dataset, "w") as f:
            f.write("input.npy\n")
    if model.build(do_quantization=dataset is not None, dataset=dataset) != 0:
        raise RuntimeError("build failed")
    if model.export_rknn(target) != 0:
        raise RuntimeError("export failed")


def main(args):
    from importlib.metadata import version

    from rknn.api import RKNN  # only in the container

    n, of = 0, 1
    if "--part" in args:
        at = args.index("--part")
        n, of = map(int, args[at + 1].split("/"))
        del args[at : at + 2]
    probes_dir, out, platforms = args[0], args[1], args[2:]
    with open(os.path.join(probes_dir, "probes.json")) as f:
        probes = json.load(f)[n::of]
    for platform in platforms:
        folder = os.path.join(out, platform)
        scratch = os.path.join(folder, "part%d" % n)
        os.makedirs(scratch, exist_ok=True)
        os.chdir(scratch)  # the toolkit leaves files where it runs
        listed = []
        for e in probes:
            e = dict(e, platform=platform, toolkit=version("rknn-toolkit2"))
            target = os.path.join(folder, e["file"].replace(".onnx", ".rknn"))
            model = RKNN(verbose=False)
            try:
                convert(model, e, os.path.join(probes_dir, e["file"]), target, platform, scratch)
                e["rknn"] = os.path.basename(target)
            except Exception as x:  # the toolkit raises anything
                e["error"] = ("%s: %s" % (type(x).__name__, x)).strip().split("\n")[-1][:300]
            finally:
                model.release()
            listed.append(e)
        with open(os.path.join(folder, "probes.json" if of == 1 else "probes.%d.json" % n), "w") as f:
            json.dump(listed, f, indent=1)
        print("%s: %d of %d converted" % (platform, sum("rknn" in e for e in listed), len(listed)))


if __name__ == "__main__":
    main(sys.argv[1:])
