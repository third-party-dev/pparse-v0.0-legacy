"""Deprecated: pickle VM objects are now nodes (see ``thirdparty.pparse.lazy.pickle.node``).

These aliases keep ``isinstance`` checks in older code working:

- ``ReduceCall`` -> ``ReduceNode``
- ``NewCall`` -> ``NewNode``
- ``PersistentCall`` -> ``PersistentNode``
- ``StackMark`` -> ``MarkNode``

The old constructors are gone; the pickle VM creates these nodes itself.
"""

from __future__ import annotations

from thirdparty.pparse.lazy.pickle.node import (  # noqa: F401
    CallNode,
    MarkNode,
    NewNode,
    PersistentNode,
    ReduceNode,
    try_decode_and_strip,
)

ReduceCall = ReduceNode
NewCall = NewNode
PersistentCall = PersistentNode
StackMark = MarkNode
