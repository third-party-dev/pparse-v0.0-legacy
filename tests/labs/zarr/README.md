# Zarr research lab

The lab creates synthetic directory and OCDBT stores in a new scratch
directory. It compares their logical values, validates shard indexes and
CRC32C independently, and reads the arrays back with the producer. It
also tests an absent fill chunk and an unreadable OCDBT companion in a
disposable copy of a fixture. The OCDBT writer separates value and node
files so removing a value leaves the tree readable. Two metadata edits
over the same v3 chunk bytes exercise v3.1 extension declarations against
both readers. The sample files stay in scratch.
`observations.json` records per-value sizes, SHA-256 hashes, and shard
ranges relative to each value. Random backend object names, UUIDs, and
checkpoint timestamps are omitted.

Use a CPython 3.14 environment with these lab-only dependencies.

```sh
python -m pip install 'tensorstore==0.1.84' 'zarr==3.4.2' 'numpy==2.5.5' \
  'ml-dtypes==0.7.0' 'jax==0.12.1' 'jaxlib==0.12.1' 'orbax-checkpoint==0.12.13'
JAX_PLATFORMS=cpu python tests/labs/zarr/research.py /tmp/zarr-lab --orbax \
  > /tmp/zarr-observations.json
cmp tests/labs/zarr/observations.json /tmp/zarr-observations.json
```

Run from the pparse root. Leave out `--orbax` to check only TensorStore
and Zarr-Python. That run omits the Orbax observations and can use Python
3.12 or later with compatible wheels. Python 3.14 supplies the
`compression.zstd` decoder for the independent Orbax payload check.
The writers use local stores and their asyncio workers require local
socketpairs. A sandbox that blocks socketpair sends can stall the run.

## Historical v1

Use a separate Python 3.14 environment with `numpy==2.5.5` and
`fasteners==0.20`. Extract the `zarr-1.1.0/zarr` directory from the
[MIT-licensed PyPI source archive](https://files.pythonhosted.org/packages/ff/7a/e51d381854ddf32d26ddbfee684cd503ee539ebf79216553783b200db62b/zarr-1.1.0.tar.gz).
Its SHA-256 is `b64116424c03890392b600bb299dbac9284e15a72aaa3ceda83fd871fc5a7be3`.
The lab uses the source directly with a `MutableMapping` compatibility
alias. This sample selects zlib and needs no historical Blosc extension.

```sh
PYTHONPATH=/path/to/extracted/zarr-1.1.0 python tests/labs/zarr/research_v1.py \
  /tmp/zarr-v1-lab > /tmp/zarr-observations-v1.json
cmp tests/labs/zarr/observations-v1.json /tmp/zarr-observations-v1.json
```

The recorded run used zlib 1.3.1. The snapshot includes the stored bytes
and compressor version. With other zlib versions, compare the decoded
bytes and restored values even if the compressed bytes differ.
