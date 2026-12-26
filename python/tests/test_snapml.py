"""SnapML (`.dnn` of Lens Studio), a profile of protobuf with a schema written from public models: against the current pparse."""

import os
import unittest

from tests.old import plain, values
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both, opened

PATHS = there("snapml", "model.dnn", "legacy.dnn")
#: A folder with add_beard_model.dnn and remove_beard_model.dnn, which are not in the repository: their licence is not known.
SAMPLES = os.environ.get("SNAPML_SAMPLE_DIR")


def bytes_read(path, v):
    """The tree with the spans of long data read, as hexadecimal like the current pparse gives it."""
    if isinstance(v, dict):
        return {k: bytes_read(path, x) for k, x in v.items()}
    if isinstance(v, list):
        return [bytes_read(path, x) for x in v]
    if hasattr(v, "offset") and hasattr(v, "length"):
        with open(path, "rb") as f:
            f.seek(v.offset)
            return f.read(v.length).hex()
    return v


class SnapMl(Chips):
    def compare(self, paths):
        for path, old in zip(paths, values(self, "snapml:SnapML", *paths)):
            r, n = opened(path, "ns+snapml:")
            self.assertEqual(bytes_read(path, plain(r, r.store.children(n)[0])), old, path)

    def test_against_the_current_pparse(self):
        self.compare(PATHS)

    @unittest.skipIf(SAMPLES is None, "SNAPML_SAMPLE_DIR: a folder of the public models")
    def test_public_models(self):
        self.compare([os.path.join(SAMPLES, n) for n in ("add_beard_model.dnn", "remove_beard_model.dnn")])

    def test_damaged(self):
        for path in PATHS:
            damage(self, path, "ns+snapml:", 1)
        self.assertEqual(self.message(data(PATHS[0])[:-3], "snapml", "truncated")[:8], "the file")

    def test_both_hosts(self):
        both(self, ["ns+snapml:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
