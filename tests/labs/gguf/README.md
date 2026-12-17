# GGUF lab (yannt-ygr)

Oracle tools; never imported by pparse or the unit tests. Evidence for `docs/formats/FORMAT-gguf.md`.

- `gguf_walk.py FILE [--regions]`: independent stdlib walker. Tiles the file into header, KV,
  tensor-info, padding and tensor regions; reports `tiled` (offsets == running padded size),
  zero padding, trailing bytes, endianness (ggml's version-low-16-bits test). Not a reference
  implementation: no hostile-input checks, loads the whole file.
- `gguf_gen.py OUTDIR`: writes `samples/` with gguf-py (`pip install gguf numpy` in a venv;
  used gguf 0.19.0, numpy 2.5.5): `plain` (all 13 KV types incl. nested array), `align64`,
  `bigendian`, `allquant` (every type gguf-py knows, raw bytes), `split-0000N-of-00003`,
  `notensors`. Note `allquant.gguf` writes Q8_1 with gguf-py's stale 40-byte block (ggml: 36).
- Oracle cross-check used: `gguf.GGUFReader(f).tensors` (name, data_offset, n_bytes) vs the
  walker's tensor regions. gguf-py 0.19.0 raises `KeyError: Duplicate GGUF.version` on
  `stories260K*.gguf`, so those files were checked by tiling only.
- Public samples (not in git): `ggml-org/models-moved` on Hugging Face, `tinyllamas/`
  (`stories260K{,-be,-infill}.gguf`, `stories15M-q4_0.gguf`, `split/stories15M-q8_0-0000N-of-00003.gguf`);
  sha256 in the FORMAT doc.
