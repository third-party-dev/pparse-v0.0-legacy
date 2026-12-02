"""Audit leaf check (PLAN-checkpoints-3-paths §9): large byte leaves must reload from their own range."""

from __future__ import annotations

import io

import pytest
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.audit import LEAF_LIMIT, audit


@pytest.mark.parametrize("make", [bytes, bytearray, io.BytesIO], ids=["bytes", "bytearray", "BytesIO"])
def test_large_leaf_without_its_own_snapshot_is_flagged(make: type) -> None:
    raw = bytes(LEAF_LIMIT + 1)
    ex = bytes_extraction(raw, "x.bin")
    ex.add_result("blob", pparse.Node.synthetic(ex.open(), make(raw), len(raw)))
    report = audit(ex)
    assert not report.ok and report.leaves and "replaying an ancestor" in report.leaves[0][1]


def test_small_leaf_is_fine() -> None:
    raw = bytes(LEAF_LIMIT)
    ex = bytes_extraction(raw, "x.bin")
    ex.add_result("blob", pparse.Node.synthetic(ex.open(), raw, len(raw)))
    assert audit(ex).ok
