`unigram.spm.fb` and `bpe.spm.fb` are generated from `unigram.json` and
`bpe.json` with flatc 23.5.26 and the bundled schema
(`src/thirdparty/pparse/data/fbs/sentencepiece_lite/schema.fbs`, upstream
`lite/sentencepiece_lite.fbs`). flatc uses the same C++ `FlatBufferBuilder`
as the upstream converter (`ToFlatbuffer`: `builder.Finish(offset)`, no file
identifier, defaults not forced), but these files were not made by
`spm_to_fb`: field creation order differs, and the trie and charsmap bytes are
placeholders, not real double-array tries. They are synthetic and contain no
model data from a third party. Regenerate with `generate.sh`.
