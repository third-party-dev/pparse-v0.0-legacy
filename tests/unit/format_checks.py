"""Checks shared by the day 7/8 format tests."""

import io

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import ProbeInput


def sample(raw, name="file.bin", size=None):
    head = raw[: 64 * 1024]
    tail = raw[-4096:] if len(raw) > len(head) else b""
    return ProbeInput(name, name, len(raw) if size is None else size, head, tail)


def check_probe(probe, own, positives, name="file.bin"):
    """Every positive matches; no load-order fixture of another format does (under its own name)."""
    from test_load_order import CASES

    for raw in positives:
        assert probe(sample(raw, name)) is not None
    for case_name, case in CASES.items():
        if case_name.split(":")[0] not in own:
            assert probe(sample(case.doc, case.name)) is None, case_name


def check_truncation(view_class, raw, name, cuts=40):
    """A cut file never raises out of a tolerant view's parse except as a recorded error."""
    positions = sorted({1, len(raw) - 1, *range(0, len(raw), max(1, len(raw) // cuts))})
    for cut in positions:
        view = view_class().from_bytesio(io.BytesIO(raw[:cut]), name)
        for error in view.errors:
            assert isinstance(error, (pparse.EndOfDataException, pparse.UnsupportedFormatException)), (cut, error)
