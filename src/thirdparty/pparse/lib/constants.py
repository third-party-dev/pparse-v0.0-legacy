"""pparse constants"""

from typing import Final

# Generally, rerun the parser on same node.
AGAIN: Final[int] = 1
# Generally, run the parser on parent node.
ASCEND: Final[int] = 2

# Generally, rerun the parser on same node (i.e. AGAIN), plus
# pop the state stack if there is more than one state pending.
NEXT: Final[int] = 3

# Largest in-memory buffer (bytes) that XML export may embed inline (base64).
# Larger buffers must be rebuilt from their provenance recipe instead.
# Runtime adjustable: assign to thirdparty.pparse.lib.constants.INLINE_BUFFER_MAX,
# or pass an override per export.
INLINE_BUFFER_MAX: int = 64 * 1024
