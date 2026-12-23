# Circle lab

The four public Samsung ONE models are not kept here: their redistribution terms were not established. Fetch them into a
directory of their own under the names below and run the sample checks with `PPARSE_CIRCLE_SAMPLES=<dir> pytest
tests/unit/test_circle_parser.py`. Sources, commits and SHA-256 are in `docs/formats/FORMAT-circle.md` (Samples).

| Name | Path in github.com/Samsung/ONE |
| --- | --- |
| `conv2d.circle` | `runtime/tests/nnfw_api/res/autocompilation/conv2d.circle` |
| `explorer.circle` | `tools/model_explorer_circle/tests/test.circle` |
| `sample.circle` | `tools/circle_plus_gen/example/sample.circle` |
| `tparam.circle` | `tools/circle_plus_gen/example/sample_tparam.circle` |

The unit tests use generated equivalents (`tests/unit/fixtures_circle.py`).
