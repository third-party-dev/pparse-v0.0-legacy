"""The litertlm parser: the sections as the current pparse has them (read only, in its own process), what they are opened as, and damaged files."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.test_flatbuffers_profiles import OLD, number
from tests.test_formats import both, errors, nodes, opened, read
from tests.test_truncation import FIXTURES

sys.path.insert(0, os.path.join(FIXTURES, "generators"))
import litertlm as make  # noqa: E402

OLD_SCRIPT = """
import json, sys
from thirdparty.pparse.view.litertlm import LiteRtLm
v = LiteRtLm().open_fpath(sys.argv[1])
entries = lambda l: {e["key"]: e["value"] for e in l}
out = [[v.section(i).name().rsplit("/", 1)[-1], s["type"], s["offset"], s["length"], entries(s["items"])] for i, s in enumerate(v.sections())]
print(json.dumps([v.root_node().value["version"], entries(v.metadata()), out]))
"""
SECTIONS, AUDIO = (os.path.join(FIXTURES, n) for n in ("sections.litertlm", "audio.litertlm"))


def entries(v):
    return {k: number(x) for k, x in v.pairs}


class LiteRtLm(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def look(self, data):
        """The names of the sections, each with its errors, and the errors of the file."""
        path = os.path.join(self.dir, "a.litertlm")
        with open(path, "wb") as f:
            f.write(data)
        r, n = opened(path, "ns+litertlm:")
        return [(v["name"], [m for _, m in e]) for v, e in nodes(r, n, "section")], [c for c, _ in errors(r, n)]

    def test_same_sections_as_the_current_pparse(self):
        for path in (SECTIONS, AUDIO):
            run = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, path], capture_output=True, env=dict(os.environ, PYTHONPATH=OLD), timeout=100)
            if run.returncode:
                self.skipTest("the current pparse cannot be used: " + run.stderr.decode()[-300:])
            r, n = opened(path, "ns+litertlm:")
            v = dict(r.store.node(n).value.pairs)
            have = []
            for c in r.store.children(n)[1:]:
                x, span = dict(r.store.node(c).value.pairs), r.store.node(c).span
                have.append([x["name"], x["type"], span.offset, span.length, entries(x["items"])])
            self.assertEqual([v["version"], entries(v["metadata"]), have], json.loads(run.stdout))

    def test_what_the_sections_are(self):
        for part, value in (("header#ns+litertlm-header:/section_metadata/objects/5/data_type", 1), ("000-TFLiteModel.tflite#ns+tflite:/version", 3),
                            ("002-SP_Tokenizer.sentencepiece.model#ns+sentencepiece:/pieces/0/piece", "<unk>"), ("003-HF_Tokenizer_Zlib.json.zlib#ns+json:/model/type", "BPE"),
                            ("004-LlmMetadataProto.pb#ns+litertlm-llm:/start_token/token_str", "<bos>")):
            r, n = opened(SECTIONS, "ns+litertlm:/" + part)
            self.assertEqual(r.store.node(n).value, value, part)
        self.assertEqual(read(opened(SECTIONS, "ns+litertlm:")[0], SECTIONS, "ns+litertlm:/001-TFLiteWeights.weights"), make.WEIGHTS)

    def test_damaged(self):
        with open(SECTIONS, "rb") as f:
            ok = f.read()
        at, packed = 4 * make.BLOCK, 3
        names = [n for n, _ in self.look(ok)[0]]
        self.assertEqual(self.look(ok), ([(n, []) for n in names], []))

        def patched(where, new):
            return self.look(ok[:where] + new + ok[where + len(new) :])

        def says(got, message):
            self.assertEqual(got, ([(n, [message] if i == packed else []) for i, n in enumerate(names)], []))

        says(patched(at, struct.pack("<Q", 3)), "the tokenizer does not have the length that is written before it")
        says(patched(at, bytes(8)), "the length before the compressed tokenizer is not valid")
        says(patched(at + 20, b"\xff" * 9), "the compressed tokenizer is damaged")
        self.assertEqual(patched(8, struct.pack("<I", 2)), ([], ["unsupported"]))
        self.assertEqual(patched(24, struct.pack("<Q", 1 << 40)), ([], ["malformed"]))
        self.assertEqual(self.look(ok[: at + 5]), ([(n, []) for n in names[:packed]], ["truncated"]))
        begin = ok.index(struct.pack("<Q", at))
        says(patched(begin, struct.pack("<Q", 33)), "the section is not a range after the header")
        says(patched(begin, struct.pack("<Q", make.BLOCK + 9)), "the section is over another one")
        # The root leads nowhere: there are no sections.
        self.assertEqual(patched(32, struct.pack("<I", 1 << 20)), ([], ["malformed"]))

    def test_both_hosts(self):
        cut = os.path.join(self.dir, "cut.litertlm")
        with open(SECTIONS, "rb") as f, open(cut, "wb") as g:
            g.write(f.read()[:65590])
        both(self, ["ns+litertlm:/003-HF_Tokenizer_Zlib.json.zlib"], [SECTIONS, cut], whole=True)


if __name__ == "__main__":
    unittest.main()
