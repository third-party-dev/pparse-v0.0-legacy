# MXNet format lab

Generate the tiny checkpoint fixtures with CPU MXNet 1.9.1 and NumPy 1.23.5
on Python 3.11. Run `python -I generate.py` in an empty working directory.
The generator prints SHA-256 hashes of files and tensor payloads for
comparison. It also feeds a synthetic V1 record to the MXNet loader.
Nothing here is imported by pparse.

The optional public legacy test expects `MXNET_SQUEEZENET_SYMBOL` to point to
the Symbol JSON beside its parameters. Their URLs and hashes are in
[FORMAT-mxnet.md](../../../docs/formats/FORMAT-mxnet.md).
