"""Decode every ISO/IEC 15938-18 conformance stream in a directory and report what pparse could not read.

The streams are not in the repository (ISO licence). Streams that encode one model under different coding
rules should give identical tensors; see docs/formats/FORMAT-nnr.md.

    python -I check_conformance.py <directory of .nctm files>
"""

import collections
import glob
import hashlib
import os
import sys

from thirdparty.pparse.view.nnr import NNR

counts: collections.Counter = collections.Counter()
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.nctm"))):
    view = NNR().open_fpath(path)
    digest = hashlib.sha256()
    for unit, _chunks, _problem in view.data_units():  # partial data units count as one
        if "opaque_reason" in unit:
            continue
        try:
            for name, values in sorted(view.unit_values(unit["index"]).items()):
                digest.update(name.encode() + values)
            counts["decoded"] += 1
        except Exception as e:  # report and go on to the next unit
            counts["failed"] += 1
            print(os.path.basename(path), unit["index"], type(e).__name__, e)
    print(os.path.basename(path), digest.hexdigest()[:16])
print(dict(counts))
