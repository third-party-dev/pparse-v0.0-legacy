# NNabla oracle

Use an otherwise empty working directory. Obtain these files from the
[NNabla revision 3bad668664c6](https://github.com/sony/nnabla/tree/3bad668664c693a9df5528b676164ee5ff7975e2).

| Upstream path | Local filename |
| --- | --- |
| `mnist_nnp/lenet_010000.nnp` | `lenet.nnp` |
| `src/nbla/proto/nnabla.proto.tmpl` | `nnabla.proto.tmpl` |
| `build-tools/code_generator/functions.yaml` | `functions.yaml` |
| `build-tools/code_generator/solvers.yaml` | `solvers.yaml` |
| `build-tools/code_generator/api_levels.yaml` | `api_levels.yaml` |
| `python/src/nnabla/utils/converter/nnablart/nnb.py` | `nnb.py` |
| [C Runtime 3841b62 network.h](https://github.com/sony/nnabla-c-runtime/blob/3841b62cf2970d9a9ee69673b0bbfd8dfaf45c5a/include/nnablart/network.h) | `network.h` |

Use protobuf, NumPy, h5py, Mako, PyYAML and `protoc` in the lab environment.
From the pparse package root run these commands with the chosen work directory.

```sh
python tests/labs/nnabla/oracle.py "$NNABLA_LAB_DIR"
PPARSE_NNABLA_ORACLE="$NNABLA_LAB_DIR" python -m pytest tests/unit/test_nnabla_parser.py
```

The function argument table is rebuilt separately:

```sh
python3 -I tests/labs/nnabla/argcodes.py "$NNABLA_LAB_DIR" src/thirdparty/pparse/data/nnabla-nnb-args.json
```

The lab produces `nnabla.proto`, `nnabla.pb`, `nnabla-nnb-ops.json`, and
temporary NNB/HDF5 samples. The schema belongs under
`src/thirdparty/pparse/data/proto/`, and the operator table under
`src/thirdparty/pparse/data/`. The upstream license is distributed beside
the descriptor. The public and generated samples stay in the lab directory.
