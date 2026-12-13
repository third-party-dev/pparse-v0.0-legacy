# TensorFlow table lab

These producers write tiny TensorFlow V1 and V2 checkpoints and a native
LevelDB table. Build and run them in scratch space. TensorFlow is an optional
lab dependency. The pparse package and its tests can consume the recorded
oracles without importing TensorFlow.

## TensorFlow

Verified on Python 3.14 with CPU TensorFlow 2.22.0. Run from this directory.

```sh
scratch=$(mktemp -d)
python3 -m pip install --target "$scratch/deps" 'tensorflow-cpu==2.22.0'
PYTHONPATH="$scratch/deps" TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=1 \
    TF_NUM_INTEROP_THREADS=1 python3 generate.py "$scratch/checkpoints"
```

The whole-tensor fixtures use Save and SaveV2, with float32, int64 and byte
strings. The sliced fixtures use SaveSlices and SaveV2 with two slices of
one tensor. The generator records values from `tf.train.load_checkpoint`
for whole tensors and `RestoreSlice` or `RestoreV2` for sliced tensors.

The older TF Serving sample and companion can be retrieved through the
references in the [format document](../../docs/formats/FORMAT-tf-table.md).
The Phase B walk used the host's `libsnappy.so.1` to independently decompress
the raw Snappy block. Neither the library nor the public binaries are required
to run the fixture writers.

## LevelDB

Verified with LevelDB 1.23 and a POSIX C++17 compiler. Place the source
distribution in scratch space, and set `leveldb_source` to that directory.
This builds the native producer and reader without Snappy support.

```sh
sources=$(sed -n 's@^ *"\(\(db\|table\|util\)/[^"]*\.cc\)"@\1@p' \
    "$leveldb_source/CMakeLists.txt" | rg -v 'windows|test|bench|leveldbutil' | sort -u)
lab=$(pwd)
(
    cd "$leveldb_source"
    c++ -std=c++17 -O1 -pthread -DLEVELDB_PLATFORM_POSIX=1 -I. -Iinclude \
        "$lab/leveldb_fixture.cc" $sources -o "$scratch/leveldb_fixture"
)
"$scratch/leveldb_fixture" "$scratch/leveldb-control"
```

The native DB reader verifies the values and writes an independent text dump.
The control includes an empty user key, internal key trailers, multiple data
blocks and a Bloom-filter meta block.

[observations.json](observations.json) records source sizes and SHA-256 digests,
block checksums and ranges, restart arrays, and selected values. Offsets
inside entries are decoded-block-relative. The LevelDB data-block entries are
abbreviated to the first and last entry, with total counts preserved.
