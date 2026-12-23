"""Facts about TNN files, from the reference loader (source/tnn/interpreter/tnn). See docs/formats/FORMAT-tnn.md."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

MAGIC_V1, MAGIC_V2 = 0xFABC0002, 0xFABC0004
VERSIONS = {MAGIC_V1: 1, MAGIC_V2: 2}
MAX_LAYERS = 10000  # the loader refuses more resources
MAX_RECORD = 1 << 24
MAX_STRING = 1 << 16
MAX_RANK = 32

# include/tnn/core/common.h: DataType -> (dtype, bytes per element)
DTYPES = {0: ("F32", 4), 1: ("F16", 2), 2: ("I8", 1), 3: ("I32", 4), 4: ("BF16", 2), 5: ("I64", 8), 6: ("U32", 4)}

# What InterpretResource of each layer reads, in order. ``s`` string, ``i`` i32, ``b`` one-byte bool, ``r`` buffer;
# ``?field`` makes a step depend on an earlier number, ``?field=I8`` on an earlier buffer's dtype. ``q`` is the
# scale of int8 data: a float32 buffer, or (newer files) an int8 zero point and then the float32 scale.
_ELEMENT = ("r:element",)
_CONV = ("s:stored_name", "i:has_bias", "r:filter", "r:bias?has_bias")
_SCATTER = ("b:has_indices", "r:indices?has_indices", "b:has_updates", "r:updates?has_updates")
RESOURCES: Dict[str, Tuple[str, ...]] = {
    "CONVOLUTION": _CONV + ("q:?filter=I8",),
    "CONVOLUTION_1D": _CONV,
    "CONVOLUTION_3D": _CONV,
    "INNER_PRODUCT": ("s:stored_name", "r:weight", "r:bias", "q:?weight=I8"),
    "BATCH_NORM": ("r:scale", "r:bias"),
    "INST_BATCH_NORM": ("r:scale", "r:bias"),
    "BIAS_ADD": ("r:bias",),
    "BLOB_SCALE": ("q:", "r:bias"),
    "CONST": ("r:weight",),
    "CONSTANT_OF_SHAPE": ("r:value",),
    "DETECTION_POST_PROCESS": ("s:stored_name", "r:anchors"),
    "GATHER": ("i:data_in_resource", "r:data?data_in_resource", "i:indices_in_resource", "r:indices?indices_in_resource",
               "r:scale_data?data=I8"),
    "HDRGUIDE": ("r:ccm_weight", "r:ccm_bias", "r:shifts", "r:slopes", "r:projection_weight", "r:projection_bias"),
    "MATMUL": ("r:weight", "r:scale?weight=I8"),
    "PRELU": ("s:stored_name", "r:slope"),
    "SCALE": ("s:stored_name", "i:has_bias", "r:scale", "r:bias?has_bias"),
    "SCATTER": _SCATTER,
    "SCATTER_ND": _SCATTER,
}
RESOURCES["DECONVOLUTION"] = RESOURCES["CONVOLUTION"]
for _name in ("ADD", "AND", "DIV", "GREATER", "LESS", "MAXIMUM", "MINIMUM", "MUL", "SQUARED_DIFFERENCE", "SUB"):
    RESOURCES[_name] = _ELEMENT

# layer_type.cc: type strings of the layers above. A string decides; the number beside it drifted between producers.
TYPE_NAMES = {
    "Convolution": "CONVOLUTION", "Convolution_nhwc": "CONVOLUTION", "QuantizedConvolution": "CONVOLUTION",
    "QuantizedConvolution_nhwc": "CONVOLUTION", "DynamicRangeQuantizedConvolution": "CONVOLUTION",
    "Convolution1D": "CONVOLUTION_1D", "Convolution3D": "CONVOLUTION_3D", "Deconvolution": "DECONVOLUTION",
    "InnerProduct": "INNER_PRODUCT", "InnerProduct_nhwc": "INNER_PRODUCT", "QuantizedInnerProduct": "INNER_PRODUCT",
    "DynamicRangeQuantizedInnerProduct": "INNER_PRODUCT", "BatchNormalization": "BATCH_NORM", "BatchNormCxx": "BATCH_NORM",
    "BatchNormCxx_nhwc": "BATCH_NORM", "InstBatchNormCxx": "INST_BATCH_NORM", "BiasAdd": "BIAS_ADD",
    "QuantizedBiasAdd": "BIAS_ADD", "QuantizedSum": "BIAS_ADD", "BlobScale": "BLOB_SCALE", "Const": "CONST",
    "ConstantOfShape": "CONSTANT_OF_SHAPE", "DetectionPostProcess": "DETECTION_POST_PROCESS", "Gather": "GATHER",
    "DynamicRangeQuantizedGather": "GATHER", "HDRGuide": "HDRGUIDE", "MatMul": "MATMUL",
    "DynamicRangeQuantizedMatMul": "MATMUL", "PReLU": "PRELU", "PReLU_nhwc": "PRELU", "Scale": "SCALE",
    "Scatter": "SCATTER", "ScatterND": "SCATTER_ND", "Add": "ADD", "QuantizedAdd": "ADD", "And": "AND", "Div": "DIV",
    "Greater": "GREATER", "Less": "LESS", "Maximum": "MAXIMUM", "Minimum": "MINIMUM", "Mul": "MUL",
    "SquaredDifference": "SQUARED_DIFFERENCE", "Sub": "SUB",
}

_WEIGHT_INPUT = ("i:weight_input_index",)
_POOL2 = "i:pool_type i:kernel_h i:kernel_w i:stride_h i:stride_w i:pad_h i:pad_w i:kernel_index_h i:kernel_index_w " \
         "i:pad_type i:ceil_mode i:is_adaptive_pool i:output_h i:output_w"
# What InterpretProto of each layer reads after the blob names. ``i`` int, ``f`` float, ``s`` word; ``n`` a count then
# that many ints, ``nf`` the same with floats, ``n2`` two ints per count; ``*`` all remaining ints.
PARAMS: Dict[str, Tuple[str, ...]] = {
    "ArgMaxOrMin": ("i:mode", "i:axis", "i:keep_dims", "i:select_last_index"),
    "BitShift": ("i:direction", "i:bits"),
    "Cast": ("i:to",),
    "Clip": ("f:min", "f:max"),
    "Concat": ("i:axis",),
    "Const": ("n:dims",),
    "Convolution": tuple("i:group i:input_channel i:output_channel i:kernel_h i:kernel_w i:stride_h i:stride_w i:pad_h i:pad_w "
                         "i:bias i:pad_type i:dilation_h i:dilation_w i:activation_type".split()),
    "Convolution1D": tuple("i:group i:input_channel i:output_channel i:kernel i:stride i:pad_h i:pad_w i:bias i:pad_type "
                           "i:dilation i:activation_type".split()),
    "Convolution3D": tuple("i:group i:input_channel i:output_channel i:kernel_d i:kernel_h i:kernel_w i:stride_d i:stride_h "
                           "i:stride_w i:pad_d i:pad_h i:pad_w i:bias i:pad_type i:dilation_d i:dilation_h i:dilation_w "
                           "i:activation_type".split()),
    "DetectionOutput": tuple("i:num_classes i:share_location i:background_label_id i:variance_encoded_in_target i:code_type "
                             "i:keep_top_k f:confidence_threshold f:nms_threshold i:nms_top_k f:eta".split()),
    "DetectionPostProcess": tuple("i:max_detections i:max_classes_per_detection i:detections_per_class i:use_regular_nms "
                                  "f:nms_score_threshold f:nms_iou_threshold i:num_classes f:y_scale f:x_scale f:h_scale "
                                  "f:w_scale i:has_anchors i:num_anchors i:anchors_coord_num".split()),
    "Einsum": ("s:equation",),
    "Elu": ("f:alpha",),
    "Expand": ("n:shape",),
    "Flatten": ("i:axis",),
    "Gather": ("i:axis", "i:data_in_resource", "i:indices_in_resource"),
    "GatherND": ("i:batch_dims",),
    "GLU": ("i:axis",),
    "GridSample": ("i:mode", "i:pad_type", "i:align_corners"),
    "GroupNorm": ("i:group", "f:eps"),
    "HardSigmoid": ("f:alpha", "f:beta"),
    "HardSwish": ("f:alpha", "f:beta"),
    "Histogram": ("i:depth",),
    "InnerProduct": ("i:num_output", "i:has_bias", "i:transpose", "i:axis"),
    "InstBatchNormCxx": ("i:channels", "f:eps"),
    "LayerNorm": ("i:reduce_dims_size", "f:eps"),
    "LogSoftmax": ("i:axis",),
    "LRN": ("f:alpha", "f:beta", "f:bias", "i:size"),
    "LSTMONNX": ("f:clip_threshold", "i:hidden_size", "i:direction"),
    "MatMul": ("i:weight_position",),
    "NonMaxSuppression": ("i:center_point_box", "i:max_output_boxes_per_class", "f:iou_threshold", "f:score_threshold"),
    "Normalize": ("i:across_spatial", "f:epsilon", "i:channel_shared", "i:axis", "i:p"),
    "OneHot": ("i:axis", "i:depth", "f:value_off", "f:value_on"),
    "Pad": ("i:n1", "i:n2", "i:pad_t", "i:pad_b", "i:pad_l", "i:pad_r", "i:pad_c_b", "i:pad_c_e", "i:type", "f:value"),
    "PadV2": ("n2:pads", "i:type", "f:value"),
    "Permute": ("n:orders",),
    "PixelShuffle": ("i:upscale_factor",),
    "Pooling": tuple(_POOL2.split()),
    "Pooling1D": ("i:pool_type", "i:kernel", "i:stride", "i:pad", "i:kernel_index_0", "i:kernel_index_1", "i:pad_type", "i:ceil_mode"),
    "Pooling3D": tuple("i:pool_type i:kernel_d i:kernel_h i:kernel_w i:stride_d i:stride_h i:stride_w i:pad_d i:pad_h i:pad_w "
                       "i:kernel_index_d i:kernel_index_h i:kernel_index_w i:pad_type i:ceil_mode".split()),
    "Power": ("f:exponent", "f:scale", "f:shift"),
    "PReLU": ("i:channel_shared", "i:has_filler"),
    "PriorBox": tuple("nf:min_sizes nf:max_sizes i:clip i:flip nf:variances nf:aspect_ratios i:img_w i:img_h i:step_w i:step_h "
                      "f:offset".split()),
    "Reformat": ("i:src_type", "i:dst_type"),
    "Reorg": ("i:stride", "i:forward", "i:run_with_output_dims", "i:mode"),
    "Repeat": ("*:reps",),
    "Reshape": ("i:axis", "i:num_axes", "n:shape", "i:reshape_type"),
    "RoiAlign": ("i:mode", "i:output_height", "i:output_width", "i:sampling_ratio", "f:spatial_scale"),
    "ROIPooling": ("i:pool_type", "f:spatial_scale", "i:pooled_w", "i:pooled_h", "i:pooled_d"),
    "Scale": ("i:axis", "i:num_axes", "i:bias_term"),
    "Scatter": ("i:axis",),
    "ScatterElements": ("i:axis", "i:op"),
    "Selu": ("f:alpha", "f:gamma"),
    "ShuffleChannel": ("i:group",),
    "SignedMul": ("f:alpha", "f:beta", "f:gamma"),
    "Softmax": ("i:axis",),
    "SplitV": ("i:axis", "n:slices"),
    "Squeeze": ("n:axes",),
    "StridedSlice": ("n:begins", "n:ends", "n:strides"),
    "StridedSliceV2": ("n:begins", "n:ends", "n:axes", "n:strides"),
    "TopK": ("i:axis", "i:largest", "i:sorted", "i:k"),
    "Unsqueeze": ("n:axes",),
    "Upsample": ("i:mode", "f:scale_h", "f:scale_w", "i:align_corners", "i:height", "i:width"),
}
PARAMS["Deconvolution"] = PARAMS["Convolution"]
PARAMS["Tile"] = PARAMS["Repeat"]
PARAMS["SoftmaxCaffe"] = PARAMS["Softmax"]
for _name in ("Add", "And", "Div", "Greater", "Less", "Maximum", "Minimum", "Mul", "SquaredDifference", "Sub"):
    PARAMS[_name] = _WEIGHT_INPUT
for _name in ("L1", "L2", "LogSum", "LogSumExp", "Max", "Mean", "Min", "Prod", "Sum", "SumSquare"):
    PARAMS["Reduce" + _name] = ("i:keep_dims", "*:axis")
PARAMS["Reduce_Sum"] = PARAMS["ReduceSum"]


def layout(kind: str) -> Optional[List[str]]:
    """The steps of a resource of layer type ``kind``; ``None`` when TNN defines none."""
    found = TYPE_NAMES.get(kind)
    return list(RESOURCES[found]) if found else None


def base_type(kind: str) -> str:
    """The layer type without the markers of quantized and NHWC layers."""
    for prefix in ("DynamicRangeQuantized", "Quantized"):
        if kind.startswith(prefix) and kind[len(prefix) :] in PARAMS:
            return kind[len(prefix) :]
    return kind[:-5] if kind.endswith("_nhwc") else kind


def _convert(word: str, kind: str) -> Any:
    try:
        return int(word) if kind == "i" else float(word) if kind == "f" else word
    except ValueError:
        return word


def attributes(kind: str, words: List[str]) -> Dict[str, Any]:
    """Name a layer's parameters. Older files stop early, so missing ones are left out; surplus words go to ``extra``."""
    found: Dict[str, Any] = {}
    at = 0
    for step in PARAMS.get(base_type(kind), ()):
        if at >= len(words):
            break
        how, name = step.split(":")
        if how == "*":
            found[name], at = [_convert(word, "i") for word in words[at:]], len(words)
        elif how[0] == "n":
            count = _convert(words[at], "i")
            size = count * (2 if how == "n2" else 1) if isinstance(count, int) else -1
            if not 0 <= size <= len(words) - at - 1:
                if size == -1:  # "-1": no list (Reshape)
                    at += 1
                    continue
                break
            found[name] = [_convert(word, "f" if how == "nf" else "i") for word in words[at + 1 : at + 1 + size]]
            at += 1 + size
        else:
            found[name] = _convert(words[at], how)
            at += 1
    if at < len(words):
        found["extra"] = words[at:]
    return found
