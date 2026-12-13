# TFRecord research lab

The lab uses CPython and the `tensorflow-cpu==2.22.0` wheel to write raw, GZIP
and ZLIB streams. The research script checks the byte map with an independent
stdlib CRC32C calculation and compares the recovered payloads with TensorFlow's
reader and protobuf schemas. The runtime parser and unit tests have no
TensorFlow dependency.

From the pparse root, run this command in a Python environment with the wheel
installed. Use an output directory outside the repository.

```sh
TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=1 \
  TF_NUM_INTEROP_THREADS=1 python tests/labs/tfrecord/research.py \
  /tmp/tfrecord-samples > /tmp/tfrecord-observations.json
```

To include the public header-only event in the report, obtain the sample linked
in [FORMAT-tfrecord.md](../../../docs/formats/FORMAT-tfrecord.md), save it as
`tfevents`, and pass `--public-event /path/to/tfevents`. The checked-in
`observations.json` includes this optional sample. The range pairs are
zero-based and half-open. Wrapper byte hashes describe the measured build.
Compare decompressed bytes and frame checksums across compressor versions.
The iterator used as the oracle is a deprecated TensorFlow compatibility API.
