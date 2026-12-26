"""Profiles of the protobuf plugin that have no test of their own: the same tree as the current pparse gives."""

import os
import unittest

from tests.old import plain, values
from tests.test_formats import both, errors, opened
from tests.test_truncation import FIXTURES

#: Fixture: its profile, the view of the current pparse, and the field of its root that has the message.
FILES = {
    "mindir/tiny.mindir": ("mindir", "mindir:Mindir", None),
    "uff/tiny.uff": ("uff", "uff:Uff", "model"),
    "mediapipe/graph.binarypb": ("mediapipe-graph", "mediapipe:MediaPipe", "message"),
    "mediapipe/geometry.binarypb": ("mediapipe-geometry", "mediapipe:MediaPipe", "message"),
    "mediapipe/manifest.pb": ("mediapipe-manifest", "mediapipe:MediaPipe", "message"),
}


def like(new, old):
    """``old`` with what the current pparse has in another form."""
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: like(new.get(k), v) for k, v in old.items()}
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        return [like(a, b) for a, b in zip(new, old)]
    return bytes.fromhex(old).decode() if isinstance(new, str) and isinstance(old, str) and old == new.encode().hex() else old


class Profiles(unittest.TestCase):
    def test_same_tree_as_the_current_pparse(self):
        for name, (profile, view, field) in FILES.items():
            with self.subTest(name):
                path = os.path.join(FIXTURES, name)
                (old,) = values(self, view, path)
                r, n = opened(path, "ns+%s:" % profile)
                self.assertEqual(errors(r, n), [])
                new = plain(r, r.store.children(n)[0])
                self.assertTrue(new)
                self.assertEqual(new, like(new, old[field] if field else old))

    def test_text_and_binary_have_the_same_tree(self):
        (r, n), (s, m) = (opened(os.path.join(FIXTURES, "mediapipe", "graph." + e), "ns+mediapipe-graph:") for e in ("binarypb", "pbtxt"))
        a, b = plain(r, r.store.children(n)[0]), plain(s, s.store.children(m)[0])
        self.assertEqual({k: v for k, v in a.items()}, b)
        (r, n), (s, m) = (opened(os.path.join(FIXTURES, "uff", "tiny." + e), "ns+uff:") for e in ("uff", "pbtxt"))
        a, b = plain(r, r.store.children(n)[0]), plain(s, s.store.children(m)[0])
        self.assertEqual((a["graphs"][0]["nodes"][0], a["descriptors"]), (b["graphs"][0]["nodes"][0], b["descriptors"]))

    def test_both_hosts(self):
        both(self, [], [os.path.join(FIXTURES, n) for n in FILES if n not in ("mediapipe/geometry.binarypb", "mediapipe/manifest.pb")], whole=True)
        both(self, ["ns+mediapipe-manifest:"], [os.path.join(FIXTURES, "mediapipe", "manifest.pb")])


if __name__ == "__main__":
    unittest.main()
