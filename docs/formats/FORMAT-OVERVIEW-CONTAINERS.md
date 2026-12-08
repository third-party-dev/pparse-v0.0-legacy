# pparse containers: order and model choices

Date: 2026-12-07. Container tasks are subtasks of TASK-18 (`pparse cont`).
Format-level view: [FORMAT-IDENT-OVERVIEW.md](FORMAT-IDENT-OVERVIEW.md).

None of these containers has been researched yet. The order and the model / effort choices are estimates
from the nature of each format; revisit them if research turns up something harder.

| Order | Container | Task | Unblocks | Research and plan | Implement | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | msgpack | TASK-18.4 | flax | Opus / medium | Sonnet / high | Simple spec; sets the pattern for UBJSON and BSON |
| 2 | UBJSON | TASK-18.10 | xgboost (`.ubj`, `.model`) | Sonnet / medium | Sonnet / medium | Follows the msgpack pattern |
| 3 | BSON | TASK-18.3 | flux | Sonnet / medium | Sonnet / medium | Follows the msgpack pattern |
| 4 | HDF5 | TASK-18.1 | keras, hickle, parts of nnabla and caffe | Opus / high | Opus / medium | Biggest payoff and biggest job; offset-linked structures, several versions |
| 5 | protobuf-text | TASK-18.2 | text forms of caffe, caffe2, mediapipe, nnabla, paddle, uff, tf | Opus / medium | Sonnet / high | Text grammar; field types depend on the schema |
| 6 | tf-table + Snappy | TASK-18.6 | TensorFlow checkpoints | Opus / medium | Sonnet / high | Footer-first reading and block decompression; needs a Snappy codec |
| Later | tensorstore-ocdbt | TASK-18.5 | newer flax checkpoints | Opus / high | Opus / medium | Multi-file database layout |
| Later | tfrecord | TASK-18.7 | tf event files | Sonnet / medium | Sonnet / medium | Very simple record framing |
| Later | ELF | TASK-18.8 | tvm compiled `.so` | Sonnet / medium | Sonnet / medium | Well documented; only the section map is needed |
| Later | Java serialization | TASK-18.9 | weka | Opus / high | Opus / medium | Custom `writeObject` data and back-references; no weka sample yet |

Models are Opus 5.5 and Sonnet 5.5. After each implementation phase, run `/code-review` on Opus, mainly to
check hostile-input handling and resume of truncated files.
