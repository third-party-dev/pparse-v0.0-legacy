# Paddle lab (out of tree)

Exploratory tools for `docs/formats/FORMAT-paddle.md` (Beads `yannt-l10`). Nothing here is imported by
pparse or by the unit tests. Paddle is never a pparse dependency.

| Path | What |
| --- | --- |
| `oracle.py` | Writes `<sample>.oracle.json` (expected output for pparse comparison tests) for P1 programs, P2 tensor streams, P3 pickles (via `pickletools`, never loaded), P4 PIR JSON and P5 `.nb` headers. Also checks the sorted-name parameter mapping for `<stem>.pdmodel`/`.json` + `<stem>.pdiparams` pairs. |
| `gen/` | `Dockerfile` (Paddle 3.2.0 CPU wheel plus `libgomp1`), `make.py` (dygraph `jit.save` as PIR, `paddle.save` state dicts with pickle protocols 2 and 4 and the default, binary-format single tensors in 8 dtypes) and `make_legacy.py` (`FLAGS_enable_pir_api=0`, static `save_inference_model` as a ProgramDesc). |
| `samples/` | Output of `gen/` (about 10 KB, produced by us, so no third-party licence). `producer.json` records the Paddle and numpy versions. The `*.oracle.json` files come from `oracle.py`. |
| `fetch_public_samples.sh` | Downloads the public Netron test samples into a directory you name. Their licences are unknown, so do not commit them. |

## Regenerate

```bash
# samples (no network inside the container)
docker build -t pparse-lab-paddle:3.2.0-cpu gen/
docker run --rm --network none -v "$PWD/gen:/gen" -v "$PWD/samples:/out" pparse-lab-paddle:3.2.0-cpu \
  bash -c "python /gen/make.py && python /gen/make_legacy.py"

# schema for the oracle (Paddle v3.4.0, commit 9ec620dd44571852155d520574fb32ee04c4ec8d)
mkdir -p /tmp/pdproto && cd /tmp/pdproto
curl -sSLO https://raw.githubusercontent.com/PaddlePaddle/Paddle/v3.4.0/paddle/fluid/framework/framework.proto
protoc --python_out=. framework.proto

# oracle (run from outside the sample directory)
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python3 -I oracle.py --proto-dir /tmp/pdproto samples/
```

The `paddle_lite` `.nb` parameter records can be checked with
`flatc --json --raw-binary --root-type paddle.lite.fbs.proto.ParamDesc param.fbs -- rec.bin`. Get the
schemas from `Paddle-Lite/lite/model_parser/flatbuffers/{framework,param}.fbs` (develop branch, commit
8c07d68f8508b722b903f366dc6a84efb2e086ef).

The generated `.pdparams` were written with `numpy 2.4.1`, so they reference
`numpy._core.multiarray._reconstruct`. Public samples from numpy 1 use `numpy.core.multiarray`.
