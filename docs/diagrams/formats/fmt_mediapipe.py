"""MediaPipe task bundle layout. Source: docs/formats/FORMAT-mediapipe.md (File map)."""

from layout import Layout, P

d = Layout(
    "mediapipe",
    "MediaPipe task bundle (.task)",
    "A zip of stored (uncompressed) members: TFLite models and pipeline settings, with small padding so each model starts aligned.",
    facts=["A zip archive", "Members stored, not compressed", "Members are TFLite models and protobufs"],
)
f = d.file("face_landmarker.task", [
    P(0.6, "pad", "pad"),
    P(1, "index", "entry"),
    P(3, "nested", "face_detector.tflite"),
    P(0.6, "pad", "pad"),
    P(5, "nested", "face_landmarks_detector.tflite"),
    P(2, "meta", "geometry .binarypb", "settings"),
    P(3, "nested", "face_blendshapes.tflite"),
    P(2, "index", "zip directory"),
], ruler=["0", "2", "52", "229,798", "229,800", None, None, "3,758,272", "3,758,596"])
d.closing("Offsets on the ruler come from one sample. pparse opens each .tflite member with its TFLite parser.")
d.save()
