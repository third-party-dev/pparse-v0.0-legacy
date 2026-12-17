"""Constants and identification helpers of the Keras formats (docs/formats/FORMAT-keras.md).

Every name below is a string Keras itself writes: ``saving_lib.py`` (``.keras`` members, ``vars`` groups,
shard index keys) and ``legacy_h5_format.py`` (root attributes of the legacy HDF5 model).
"""

from __future__ import annotations

from typing import Iterable, Optional

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
ZIP_SIGNATURE = b"PK\x03\x04"

# Members of a native ``.keras`` zip (E4: written in this order by ``saving_lib._save_model_to_zip``; all three present
# in every sample).
CONFIG_MEMBER = "config.json"
METADATA_MEMBER = "metadata.json"
WEIGHTS_MEMBER = "model.weights.h5"
ASSETS_PREFIX = "assets/"

# Legacy HDF5 model / weights (``legacy_h5_format.py``): attribute and group names found in the first 4 KiB (E3).
LEGACY_VERSION = b"keras_version"
LEGACY_MARKERS = (b"model_weights", b"layer_names")

# Keras 3 weights store: root group names (E2: seen in 10 of 10 generated files, in the local heap in the first 1 KiB).
VARS = b"vars\x00"
LAYERS = b"layers\x00"

# Keras 3 weights-shard index (``<name>.weights.json``): keys of the JSON object (E3).
INDEX_KEYS = (b'"weight_map"', b'"metadata"')

# Longest JSON document (config.json, model_config attribute, shard index) the view reads.
MAX_JSON = 256 << 20


def zip_is_keras(names: Optional[Iterable[str]]) -> bool:
    """True for member names of a native ``.keras`` archive: config, metadata and the weights HDF5."""
    found = set(names or ())
    return {CONFIG_MEMBER, METADATA_MEMBER, WEIGHTS_MEMBER} <= found


def hdf5_kind(head: bytes) -> Optional[str]:
    """``legacy`` or ``weights`` for the first bytes of a Keras HDF5 file; ``None`` for other HDF5 files."""
    if not head.startswith(HDF5_SIGNATURE):
        return None
    window = head[:65536]
    if LEGACY_VERSION in window and any(marker in window for marker in LEGACY_MARKERS):
        return "legacy"
    if VARS in window and LAYERS in window:
        return "weights"
    return None


def is_index(head: bytes) -> bool:
    """True for the start of a ``.weights.json`` shard index (both keys appear in the head)."""
    text = head.lstrip()[:65536]
    return text.startswith(b"{") and all(key in text for key in INDEX_KEYS)
