# NNC layout lab

Evidence for `docs/formats/FORMAT-nnc.md` (Samsung) and `docs/formats/FORMAT-nnr.md` (MPEG, under `mpeg/`). Nothing here is imported by pparse or by the unit tests.

| File | Use |
| --- | --- |
| `fetch_samples.sh` | Downloads the Samsung files from their source and checks the hashes |
| `ennc.fbs` | ENNC schema, derived from the TFLite schema in `data/fbs/tflite` (Apache-2.0, modified) |
| `ncp_layout.py`, `regions.json` | Region map of the vendor files, and its output |
| `check_graph.py`, `graphs.json` | Consistency checks of the inferred graph fields, and the expected graphs. Needs `flatc` |
| `mpeg/gen.py`, `mpeg/Dockerfile` | Generates MPEG streams with NNCodec |
| `mpeg/gen_edition2.py` | Generates the profile 1 streams of `tests/data/nnr/edition2` with nncodec2 |
| `mpeg/gen_updates.py` | Generates the update chains of `tests/data/nnr/updates` with nncodec2 |
| `mpeg/shapes.py`, `mpeg/check_updates.py` | Model shapes from torchvision, and a decode of the ISO edition 2 updates with them |
| `mpeg/read_units.py` | Independent reader of the MPEG unit headers, compared with NNCodec's own decode |
| `mpeg/*.nnc`, `*.oracle.json` | Generated streams (random weights) and NNCodec's decoded names, shapes and hashes |

The Samsung files are not stored in this repository. Fetch them (MIT, 97 MB for all 11) into a directory outside it:

```sh
bash fetch_samples.sh DIR        # FSRCNN_x2.nnc only, 414 KB
bash fetch_samples.sh DIR all
```

Then, to rebuild the oracles:

```sh
python -I ncp_layout.py --json DIR/*.nnc > regions.json
python -I check_graph.py --json DIR/*.nnc > graphs.json
(cd mpeg && python -I read_units.py *.nnc)
```

To regenerate the MPEG streams, clone https://github.com/fraunhoferhhi/nncodec at
`0e3dcd2961701572d253f175754c09952a4b44c7` into a build directory as `nncodec`, copy `mpeg/Dockerfile` there, then:

```sh
docker build -t nncodec-oracle BUILD_DIR
docker run --rm --network none -u "$(id -u):$(id -g)" \
  -v "$PWD/mpeg/gen.py:/nncodec/gen.py:ro" -v "$PWD/out:/out" nncodec-oracle python gen.py
```

`gen.py` replaces NNCodec's `framework` package with stubs, so PyTorch and TensorFlow are not needed.

For the profile 1 streams, clone https://github.com/d-becking/nncodec2 at `6274109aa84b283c0ed0bec055516234d2fe3c49`
into the build directory as `nncodec2`, and build on the image above with a Dockerfile of
`FROM nncodec-oracle`, `COPY nncodec2 /nncodec2`, `WORKDIR /nncodec2`, `RUN python setup.py build_ext --inplace`:

```sh
docker build -t nncodec2-oracle BUILD_DIR
mkdir out    # Docker would create it owned by root
docker run --rm --network none -u "$(id -u):$(id -g)" -e PYTHONPATH=/nncodec2/src \
  -v "$PWD/mpeg/gen_edition2.py:/tmp/gen.py:ro" -v "$PWD/out:/out" nncodec2-oracle python /tmp/gen.py
```

`gen_updates.py` runs the same way. For the ISO updates, run `shapes.py` where torchvision is installed
(`python shapes.py > shapes.json`), then `python check_updates.py STREAM_DIR shapes.json` (a few minutes).
The ISO streams are not stored in this repository.
