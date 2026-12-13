# FlexBuffers lab

`gen.py` writes sample buffers and the value the reference Python reader
(`flatbuffers.flexbuffers`) gets from each into `samples/`. The unit test
`test_oracle` compares pparse with them and skips while `samples/` is empty.

The samples are generated output and are not committed (`samples/.gitignore`).
