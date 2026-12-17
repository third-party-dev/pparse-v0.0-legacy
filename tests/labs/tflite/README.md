# TFLite lab

`oracle.py` writes `<name>.oracle.json` (tensor names/types/shapes, buffer sizes and sha256, operators,
graph I/O, metadata names) from `flatc --json` and the shipped schema. The unit test
`tests/unit/test_tflite_parser.py::test_oracle` compares pparse with them and skips a sample whose file
or oracle is absent. Oracles are committed (derived facts only); the samples are not.

```sh
S=src/thirdparty/pparse/data/fbs/tflite/schema.fbs
python3 tests/labs/tflite/oracle.py $S tests/labs/tflite \
  multi_add=/path/multi_add.tflite mobilenet_v1_quant=/path/mobilenet_v1_1.0_224_quant.tflite \
  mobilenet_v1=/path/mobilenet_v1_1.0_224.tflite yolov5su_float32=/path/yolov5su_float32.tflite \
  yolov5su_float16=/path/yolov5su_float16.tflite
```

flatc 23.5.26 was used. `tests/unit/fixtures_tflite.py` builds the tiny multi-subgraph fixture with the
standard library; its bytes were checked once with
`flatc --json --raw-binary schema.fbs -- fixture.tflite` (the values read back as written).

Sample provenance (all local, none committed): `multi_add.tflite` (TensorFlow repo test data),
`mobilenet_v1_1.0_224{,_quant}.tflite` (RKNN-Toolkit2 examples, TOCO converted), `yolov5su_float{32,16}.tflite`
(Ultralytics export, MLIR converter; appended zip with `metadata.json`).
