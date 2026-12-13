# TensorStore OCDBT lab

The generator uses upstream TensorStore to write local fixture stores and
produce oracle dumps of their selected manifests, referenced nodes, and live
values. It is a lab tool outside the pparse package.

Run from this directory with Python 3.14 and a CPU TensorStore wheel. The
isolation directory and output should be outside the repository.

```sh
scratch=$(mktemp -d)
python3 -m pip install --target "$scratch/deps" 'tensorstore==0.1.84' 'ml-dtypes==0.5.4'
PYTHONPATH="$scratch/deps" python3 generate.py "$scratch/fixtures"
```

- `raw` and `zstd` contain identical inline and indirect values with different
  node codecs.
- `history` forces interior B+tree nodes and spills earlier generations into
  version tree leaves and interior nodes.
- `numbered` uses a configuration-only manifest plus numbered generation
  manifests.
- `merged` merges a process-local store into the parent. Its out-of-line
  value remains in the process-local data file.

`observations.json` records the specimen examined in Phase B. The list of
individual objects and file hashes is abbreviated for history and numbered
stores. The counts are for the references reachable from the selected manifest
across its retained generations, with physical extents counted once. The script
regenerates full oracle dumps. TensorStore writes random file IDs and UUIDs and
uses real commit times, so the stored byte sizes of compressed objects and file
digests can vary. Compare each new store to its accompanying oracle.
