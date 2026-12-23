# IMGDNN lab

`generate.py` writes `tests/data/imgdnn/tiny.json` and `tiny.params`: the 13-byte IMGDNN IR header
(`IMGDNN001007\n`, layout from `libimgdnn.so`, see `docs/formats/FORMAT-imgdnn.md`) in front of a hand-written
NNVM graph JSON and in front of the TVM fixture `tests/data/tvm/legacy.params`.

These are **synthetic**: no Imagination tool produced them and the vendor library has not loaded them. The
check is a child task of yannt-1pb, to run on a native aarch64 host with the Imagination NNA SDK from the
Paddle-Lite demo server (`imagination_nna_sdk.tar.gz`, sha256
`d5708cedefaa120f57a91ec75b2d13d6270b4622891f6289793e4ed87b99f939`; not committed, aarch64 libraries):
load the pair with `imgdnnCreateNetworkFromIR` and record the result in the FORMAT doc.
