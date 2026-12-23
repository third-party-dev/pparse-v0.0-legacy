# om lab

Public OM samples are not committed (their licence is unknown). `fetch.sh DIR`
downloads them from the Netron issue tracker into DIR, an empty directory, and
checks their sha256 (FORMAT-om.md, Samples). Then:

    OM_SAMPLE_DIR=DIR python3 -m pytest tests/unit/test_om_parser.py -k public
    python3 -I tests/labs/om/survey.py DIR/*.om     # header and partition table of each file

`survey.py` reads only the header and table, with no pparse import. It is the
check behind the "Versions" and "File map" tables.
