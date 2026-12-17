"""Constants of the MPEG NNR bitstream (docs/formats/FORMAT-nnr.md)."""

# A stream starts with a 4-byte start unit: size 4, type STR, independently decodable, then the profile.
START = b"\x00\x04\x02"
PROFILES = (0, 1)

STR, MPS, LPS, TPL, QNT, NDU, AGG = range(7)
UNIT_TYPES = {STR: "STR", MPS: "MPS", LPS: "LPS", TPL: "TPL", QNT: "QNT", NDU: "NDU", AGG: "AGG"}

PT_INT, PT_FLOAT, PT_RAW_FLOAT, PT_BLOCK = range(4)
PAYLOAD_TYPES = {PT_INT: "INT", PT_FLOAT: "FLOAT", PT_RAW_FLOAT: "RAW_FLOAT", PT_BLOCK: "BLOCK"}

# compressed_parameter_types
CPT_DC, CPT_LS, CPT_BN, CPT_BI = 1, 2, 4, 8

TPL_STORAGE = {0: "unrecognised", 1: "NNEF", 2: "ONNX", 3: "PyTorch", 4: "TensorFlow", 5: "pruning", 6: "reference list"}
TPL_REFLIST = 6

LONG_SIZE_MIN = 32768  # the 31-bit size form is used only from this size

# Why a data unit of an incremental update is opaque: its syntax depends on a shape it does not carry.
NO_DIMENSIONS = "tensor dimensions are not in the unit"

# Limits on values read from a file.
MAX_UNITS = 1 << 18
MAX_HEADER = 1 << 22  # bytes of one unit read to parse its header
MAX_NAMES = 4096
MAX_DIMS = 16
MAX_CODEBOOK = 1 << 16
MAX_ENTRY_POINTS = 1 << 16
MAX_EXP_GOLOMB_PREFIX = 32
MAX_CHAIN = 256  # earlier updates followed to decode one unit
