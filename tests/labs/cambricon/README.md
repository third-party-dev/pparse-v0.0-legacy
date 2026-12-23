No oracle: CNRT is closed. The two public files are attachments of https://github.com/lutzroeder/netron/issues/917 without a licence,
so they are not in the repository. Unpack both into one directory and run

    PPARSE_CAMBRICON_SAMPLES=<directory> python3 -m pytest tests/unit/test_cambricon_parser.py
