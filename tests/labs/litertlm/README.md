# LiteRT-LM byte checks

The small tokenizer and audio fixtures under `tests/data/litertlm` are
Apache-2.0 fixtures from LiteRT-LM commit
`e03e442471f13e8f2ccedd0e170bc7eb92ac5576`. Their upstream paths and hashes
are in the format reference. The upstream license is stored with the
FlatBuffers schema.

The optional external-weight case reads the upstream
`runtime/testdata/test_lm_tflite_weights.litertlm` from the same revision.
Set `LITERTLM_WEIGHTS_FIXTURE` to your local copy to run it. The file remains
outside the test fixture directory.
