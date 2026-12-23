"""KModel constants and layer layouts. Sources: docs/formats/FORMAT-kmodel.md."""

# V3 layer types (kendryte-standalone-sdk kpu.h ``kpu_model_layer_type_t``).
V3_LAYERS = dict(enumerate(
    """INVALID ADD QUANTIZED_ADD GLOBAL_MAX_POOL2D QUANTIZED_GLOBAL_MAX_POOL2D GLOBAL_AVERAGE_POOL2D
    QUANTIZED_GLOBAL_AVERAGE_POOL2D MAX_POOL2D QUANTIZED_MAX_POOL2D AVERAGE_POOL2D QUANTIZED_AVERAGE_POOL2D QUANTIZE
    DEQUANTIZE REQUANTIZE L2_NORMALIZATION SOFTMAX CONCAT QUANTIZED_CONCAT FULLY_CONNECTED QUANTIZED_FULLY_CONNECTED
    TENSORFLOW_FLATTEN QUANTIZED_TENSORFLOW_FLATTEN RESIZE_NEAREST_NEIGHBOR QUANTIZED_RESIZE_NEAREST_NEIGHBOR
    CHANNELWISE_DEQUANTIZE LOGISTIC""".split()
))
V3_LAYERS.update({10240: "K210_CONV", 10241: "K210_ADD_PADDING", 10242: "K210_REMOVE_PADDING", 10243: "K210_UPLOAD"})

# V3 bodies that are ``flags, input, output, <fields>``: field names, in u32 words ("f:" float32, "*3" a triple).
_POOL = ("input_shape*3", "output_shape*3", "kernel*2", "stride*2", "padding*2")
_QUANT = ("count", "f:scale", "f:bias")
_RESIZE = ("input_shape*3", "out_width", "out_height", "align_corners")
V3_FIELDS = {
    5: ("kernel_size", "channels"), 8: _POOL, 11: _QUANT, 12: _QUANT, 13: ("count",), 15: ("channels",),
    18: ("in_channels", "out_channels", "activation"), 20: ("shape*3",), 21: ("shape*3",), 22: _RESIZE, 23: _RESIZE,
    10241: ("channels",), 10242: ("channels",), 10243: ("shape*3",),
}

# V4 (nncase 0.2) opcodes. Layout tokens, in order: I/O = input/output memory_range, s:name = u32[4],
# i:/f:/e: name = int32 / float32 / enum word, p:name = before+after int32 pair, P:name = four pairs.
_CONV = "I O s:input_shape i:groups i:out_channels p:padding_h p:padding_w i:filter_h i:filter_w i:stride_h i:stride_w i:dilation_h i:dilation_w"
_DEPTHWISE = _CONV.replace(" i:groups", "")
_WINDOW = "I O e:reduce_op s:input_shape p:padding_h p:padding_w i:filter_h i:filter_w i:stride_h i:stride_w i:dilation_h i:dilation_w"
_ACT = " f:activation_min f:activation_max"
_QCONV = " i:input_offset i:filter_offset i:output_mul i:output_shift i:output_offset"
_BINARY = "I I O e:binary_op s:a_shape s:b_shape s:output_shape"
_MATMUL = "I I O i:a_rows i:a_cols i:b_cols"
V4_NODES = {
    0x00: ("binary", _BINARY + _ACT),
    0x01: ("concat", None),
    0x02: ("conv2d", _CONV + _ACT),
    0x03: ("dequantize", "I O i:zero_point f:scale"),
    0x04: ("matmul", _MATMUL + _ACT),
    0x05: ("pad", "I O s:input_shape P:paddings"),
    0x06: ("quantize", "I O i:zero_point f:scale"),
    0x07: ("reduce", "I O e:reduce_op s:input_shape s:output_shape f:init_value"),
    0x08: ("reduce_window2d", _WINDOW + " f:init_value" + _ACT),
    0x09: ("memory_copy", "I O"),
    0x0A: ("resize_image", "I O e:reduce_op s:input_shape i:out_h i:out_w e:mode"),
    0x0B: ("softmax", "I O"),
    0x0C: ("transpose", "I O s:input_shape s:perm"),
    0x0D: ("strided_slice", "I O s:input_shape s:begin s:end s:strides"),
    0x0E: ("unary", "I O e:unary_op"),
    0x0F: ("quantized_conv2d", _CONV + _QCONV),
    0x10: ("quantized_matmul", _MATMUL + " i:input_a_offset i:input_b_offset i:output_mul i:output_shift i:output_offset"),
    0x11: ("quantized_binary", _BINARY),
    0x12: ("table_lookup1d", "I I O"),
    0x13: ("conv2d_transpose", _CONV + _ACT),
    0x14: ("nnil_unary_method", "I O"),
    0x1001: ("cpu_conv2d", _CONV + _ACT),
    0x1002: ("cpu_depthwise_conv2d", _DEPTHWISE + _ACT),
    0x1003: ("cpu_reduce_window2d", _WINDOW + _ACT),
    0x1004: ("cpu_quantized_conv2d", _CONV + _QCONV),
    0x1005: ("cpu_quantized_depthwise_conv2d", _DEPTHWISE + _QCONV),
    0x2001: ("kpu_upload", "I O s:input_shape"),
    0x2002: ("kpu_conv2d", None),
}
V4_ENUMS = {
    "binary_op": ("add", "sub", "mul", "div", "min", "max"),
    "reduce_op": ("mean", "min", "max", "sum"),
    "unary_op": ("abs", "ceil", "cos", "exp", "floor", "log", "neg", "rsqrt", "sin", "square"),
    "mode": ("bilinear", "nearest_neighbor"),
}
V4_MEMORY = ("const", "main", "kpu")
V4_DTYPES = ("F32", "U8")

# V5+ (nncase 1.x and later).
V5_DTYPES = ("I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "F16", "F32", "F64", "BF16")
V5_MEMORY = {0: "input", 1: "output", 2: "rdata", 3: "data", 4: "shared_data", 64: "kpu"}
TARGETS = ("cpu", "k210")
