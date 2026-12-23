"""Versioned ML.NET component bodies verified in FORMAT-mlnet.md."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window

from .idv import codec as idv_codec
from .idv_codecs import FIXED
from .meta import Fields, region, string_at
from .state import Bytes, Complete, MlnetState

PAIRS = {"CopyTransform", "KeyToValueTransform", "TermTransform"}
LINEAR = {"LinearRegressionExec", "Linear2CExec", "PoissonRegressionExec"}
MULTICLASS = {"MulticlassLinear", "MultiClassLRExec"}
PREDICTION = {"RegressionPredXfer", "MulticlassPredXfer"}
WIDTHS = {"F32": 4, "F64": 8, "I32": 4, "U32": 4}
# Tree ensembles (Microsoft.ML.FastTree e33e0ef): loader -> (VerDefaultValueSerialized, VerCategoricalSplitSerialized).
# Readable versions run from the first to the second; both carry the feature count (VerNumFeaturesSerialized is older).
TREE_ENSEMBLES = {
    "FastTreeRegressionExec": (0x10004, 0x10005),
    "FastTreeBinaryExec": (0x10004, 0x10005),
    "FastTreeRankerExec": (0x10004, 0x10005),
    "FastTreeTweedieExec": (0x10002, 0x10003),
    "FastForestBinaryExec": (0x10005, 0x10006),
    "FastForestRegressionExec": (0x10005, 0x10006),
}
TREE_KINDS = {0: "regression", 2: "quantile"}  # InternalRegressionTree.TreeType; 1 (affine) is unsupported upstream
# Microsoft.ML.ImageAnalytics e33e0ef: column-pair transformers and the version range each decoder reads.
IMAGE_TRANSFORMS = {"ImageLoaderTransform": (0x10001, 0x10003), "ImageScalerTransform": (0x10003, 0x10003),
                    "ImagePixelExtractor": (0x10002, 0x10003)}  # fmt: skip
RESIZING = {0: "IsoPad", 1: "IsoCrop", 2: "Fill"}
ANCHORS = {0: "Right", 1: "Left", 2: "Top", 3: "Bottom", 4: "Center"}
COLOR_ORDERS = {1: "ARGB", 2: "ARBG", 3: "ABRG", 4: "ABGR", 5: "AGRB", 6: "AGBR"}
DATA_KINDS = {9: "F32", 10: "F64"}  # InternalDataKind R4, R8: the only normalizer input kinds (Normalizer.cs LoadType)


def _header(node):
    return node.ctx().parent().value["header"]


def _fields(node):
    return Fields(node.ctx().reader())


def _commit(node, fields):
    node.ctx().seek(fields.tell())


def _tensor(node, name, dtype, shape, span, **extra):
    ctx = node.ctx()
    data, base, _ = source_window(ctx.parser().source())
    start, length = span
    return {
        "name": name,
        "type": dtype,
        "shape": shape,
        "offset": start - base,
        "nbytes": length,
        "elem_count": length // WIDTHS[dtype],
        **extra,
        "data": ctx.parser().new_node(node, reader=data.open(start), length=length, state=Bytes),
    }


def _done(node, evidence="component body bytes outside the verified fields"):
    ctx = node.ctx()
    _, base, _ = source_window(ctx.parser().source())
    if ctx.left():
        node._value["regions"].append(region("opaque", "model body", ctx.tell() - base, ctx.left(), evidence))
    ctx._next_state(Complete)
    return pparse.ASCEND


class BodyStart(MlnetState):
    def parse_data(self, node):
        ctx = node.ctx()
        header = _header(node)
        loader, version = header["loader"], header["model_written"]
        if loader == "TransformerChain" and version == 0x10001:
            fields = _fields(node)
            count = fields.count(4)
            node._value.update(count=count, scopes=[])
            _commit(node, fields)
            ctx._next_state(Scopes)
        elif (
            (loader in PAIRS and version == (0x10003 if loader == "TermTransform" else 0x10001))
            or loader == "ConcatTransform"
            and version == 0x10003
            or loader == "Normalizer"
            and version in (0x10001, 0x10002)
            or loader in IMAGE_TRANSFORMS
            and IMAGE_TRANSFORMS[loader][0] <= version <= IMAGE_TRANSFORMS[loader][1]
        ):
            fields = _fields(node)
            count = fields.count(8, 0)
            node._value.update(count=count, columns=[])
            _commit(node, fields)
            ctx._next_state(Columns)
        elif loader == "OnnxTransform" and version in (0x10002, 0x10003):
            ctx._next_state(Onnx)
        elif loader == "TermManager" and version in (0x10001, 0x10002):
            ctx._next_state(TermMaps)
        elif loader == "AffineNormExec" and version in (0x10002, 0x10003):
            ctx._next_state(AffineNorm)
        elif loader in PREDICTION and version in (0x10001, 0x10002):
            ctx._next_state(Prediction)
        elif loader in LINEAR and version in (0x10001, 0x20001, 0x20002):
            ctx._next_state(Linear)
        elif loader in MULTICLASS and version in (0x10001, 0x10002):
            ctx._next_state(Multiclass)
        elif loader in TREE_ENSEMBLES and TREE_ENSEMBLES[loader][0] <= version <= TREE_ENSEMBLES[loader][1]:
            fields = _fields(node)
            if fields.i32() != 4:
                raise pparse.UnsupportedFormatException("invalid ML.NET FastTree float width")
            count = fields.count(21, 20)
            categorical = version >= TREE_ENSEMBLES[loader][1]
            node._value.update(tree_count=count, trees=[], tree_format={"categorical": categorical, "default_values": True})
            _commit(node, fields)
            ctx._next_state(Tree)
        else:
            return _done(node, "component signature or version has no verified body decoder")
        return pparse.AGAIN


class Scopes(MlnetState):
    def parse_data(self, node):
        value = node._value
        if len(value["scopes"]) == value["count"]:
            return _done(node)
        fields = _fields(node)
        scope = fields.i32()
        value["scopes"].append(scope)
        _commit(node, fields)
        return pparse.AGAIN


class Columns(MlnetState):
    def parse_data(self, node):
        fields = _fields(node)
        value = node._value
        loader = _header(node)["loader"]
        if len(value["columns"]) == value["count"]:
            if loader == "TermTransform":
                flags = fields.take(value["count"])
                if any(flag > 1 for flag in flags):
                    raise pparse.UnsupportedFormatException("invalid ML.NET term text-metadata flag")
                value["attributes"]["text_metadata"] = list(map(bool, flags))
                _commit(node, fields)
            elif loader in IMAGE_TRANSFORMS:
                value["attributes"].update(_image_settings(node, fields, loader, len(value["columns"])))
                _commit(node, fields)
            elif loader == "Normalizer":  # NormalizingTransformer.SaveModel: one input type per column
                value["attributes"]["input_types"] = [
                    _normalizer_type(fields, _header(node)["model_written"]) for _ in value["columns"]
                ]
                _commit(node, fields)
            return _done(node)
        output = string_at(node, fields.i32())
        if loader == "ConcatTransform":
            count = fields.count(8)
            inputs = []
            aliases = []
            for _ in range(count):
                inputs.append(string_at(node, fields.i32()))
                aliases.append(string_at(node, fields.i32(), nullable=True))
        else:
            inputs = [string_at(node, fields.i32())]
            aliases = []
        value["columns"].append({"output": output, "inputs": inputs, "aliases": aliases})
        value["outputs"].append(output)
        value["inputs"].extend(inputs)
        _commit(node, fields)
        return pparse.AGAIN


def _image_settings(node, fields, loader, count):
    """What each image transformer writes after its column pairs (ImageLoader.cs, ImageResizer.cs,
    ImagePixelExtractor.cs SaveModel/ColumnOptions.Save)."""
    version = _header(node)["model_written"]
    if loader == "ImageLoaderTransform":
        settings = {"image_folder": string_at(node, fields.i32(), nullable=True)}
        if version >= 0x10003:
            (flag,) = fields.unpack("B")
            settings["image_type_output"] = bool(flag)
        return settings
    columns = []
    for _ in range(count):
        if loader == "ImageScalerTransform":
            width, height, resizing, anchor = fields.unpack("iiBB")
            if width <= 0 or height <= 0 or resizing not in RESIZING or anchor not in ANCHORS:
                raise pparse.UnsupportedFormatException("invalid ML.NET image resize settings")
            columns.append({"width": width, "height": height, "resizing": RESIZING[resizing], "anchor": ANCHORS[anchor]})
            continue
        (colors,) = fields.unpack("B")
        order = fields.unpack("B")[0] if version > 0x10002 else 1  # BeforeOrderVersion: ARGB
        as_float, offset, scale, interleave = fields.unpack("BffB")
        if not colors or colors & ~0x0F or order not in COLOR_ORDERS or as_float > 1 or interleave > 1:
            raise pparse.UnsupportedFormatException("invalid ML.NET pixel extraction settings")
        columns.append({"colors": [name for bit, name in ((1, "A"), (2, "R"), (4, "G"), (8, "B")) if colors & bit],
                        "order": COLOR_ORDERS[order], "output_float": bool(as_float), "offset": offset, "scale": scale,
                        "interleave": bool(interleave)})  # fmt: skip
    return {"columns": columns}


class Onnx(MlnetState):
    """``OnnxTransformer.SaveModel``: input names, output names, custom shapes, and (v1.3) the protobuf recursion limit.
    The model itself is the ``OnnxModel`` side stream. v1.2 bodies written before custom shapes existed end after the
    output names (TinyYolo sample), so the custom-shape count is read only when the body continues."""

    def parse_data(self, node):
        fields = _fields(node)
        value = node._value
        inputs = [string_at(node, fields.i32()) for _ in range(fields.count(4))]
        outputs = [string_at(node, fields.i32()) for _ in range(fields.count(4))]
        if not inputs or not outputs:
            raise pparse.UnsupportedFormatException("ML.NET ONNX transform without inputs or outputs")
        shapes = {}
        if fields.left():
            for _ in range(fields.count(8)):
                name = string_at(node, fields.i32())
                shapes[name] = list(fields.unpack(f"{fields.count(4)}i"))
            value["attributes"]["custom_shapes"] = shapes
        else:
            value["attributes"]["custom_shapes_written"] = False
        if _header(node)["model_written"] >= 0x10003:
            value["attributes"]["recursion_limit"] = fields.i32()
        value["inputs"].extend(inputs)
        value["outputs"].extend(outputs)
        _commit(node, fields)
        return _done(node)


MAX_TERMS = 1 << 24


class TermMaps(MlnetState):
    """``ValueToKeyMappingTransformer`` vocabulary (TermManager): i32 map count, then per map a type byte (v1.2;
    v1.1 maps are all text) and either i32 count + string ids (text) or an IDV codec descriptor, i32 count and the
    codec's value block. Only fixed-width codecs have a self-delimiting block here; other codecs end the decode."""

    def parse_data(self, node):
        fields = _fields(node)
        value = node._value
        maps = []
        typed = _header(node)["model_written"] >= 0x10002
        for index in range(fields.count(1)):
            kind = fields.unpack("B")[0] if typed else 0
            if kind == 0:
                count = fields.count(4)
                if count > MAX_TERMS:
                    raise pparse.UnsupportedFormatException("ML.NET term map exceeds reader bounds")
                maps.append({"type": "STRING", "terms": [string_at(node, i) for i in fields.unpack(f"{count}i")]})
                continue
            if kind != 1:
                raise pparse.UnsupportedFormatException(f"invalid ML.NET term map type {kind}")
            desc, _, _ = idv_codec(fields)
            count = fields.count(1)
            if desc["codec"] not in FIXED or desc.get("opaque_parameters") or count > MAX_TERMS:
                value["attributes"]["term_maps"] = maps
                _commit(node, fields)
                return _done(node, f"ML.NET term map codec {desc['codec']!r} is not decoded")
            width = struct.calcsize("<" + FIXED[desc["codec"]])
            span = fields.span(count * width)
            entry = {"type": desc["type"] or desc["codec"], "count": count}
            if desc["type"] in WIDTHS:
                value["tensors"].append(_tensor(node, f"terms_{index}", desc["type"], [count], span))
                entry["tensor"] = f"terms_{index}"
            maps.append(entry)
        if len(maps) != len(value.get("columns") or maps):
            raise pparse.UnsupportedFormatException("ML.NET term map count does not match the columns")
        value["attributes"]["term_maps"] = maps
        _commit(node, fields)
        return _done(node)


def _normalizer_type(fields, version):
    """``ColumnOptions.LoadType``: v1 ``bool vector, i32 size, u8 kind``; v2 ``bool vector, u8 kind[, i32[] dims]``."""
    if version < 0x10002:
        vector, size, kind = fields.unpack("BiB")
        dims = [size] if vector else []
    else:
        vector, kind = fields.unpack("BB")
        dims = list(fields.unpack(f"{fields.count(4)}i")) if vector else []
    if vector > 1 or kind not in DATA_KINDS or any(dim <= 0 for dim in dims):
        raise pparse.UnsupportedFormatException("invalid ML.NET normalizer input type")
    return {"type": DATA_KINDS[kind], "shape": dims}


class AffineNorm(MlnetState):
    """``AffineNormSerializationUtils`` (NormalizeColumnSng/Dbl.cs): width, feature count, morph indices, scales,
    offsets. From v1.3 scales multiply (v1.2 divides); the layout is the same."""

    def parse_data(self, node):
        fields = _fields(node)
        width, size, morph = fields.unpack("iii")
        if width not in (4, 8) or size <= 0 or not -1 <= morph < size:
            raise pparse.UnsupportedFormatException("invalid ML.NET affine normalizer header")
        dtype = "F32" if width == 4 else "F64"
        indices = fields.span(4 * morph) if morph > 0 else None
        count = size if morph == -1 else morph
        if fields.count(width) != count:
            raise pparse.UnsupportedFormatException("ML.NET affine scale count does not match its features")
        scales = fields.span(width * count)
        offsets = fields.count(width)
        if offsets not in (0, count):
            raise pparse.UnsupportedFormatException("ML.NET affine offset count does not match its scales")
        offset_span = fields.span(width * offsets)
        value = node._value
        # Sparse ("morphed") normalizers list only the features they change; the others pass through unchanged, so
        # the scales are not zero-filled into a dense vector.
        if indices:
            value["tensors"].append(_tensor(node, "indices", "I32", [morph], indices))
        value["tensors"].append(_tensor(node, "scale", dtype, [count], scales))
        if offsets:
            value["tensors"].append(_tensor(node, "offset", dtype, [offsets], offset_span))
        value["attributes"].update(
            feature_count=size, sparse=bool(indices), scales_multiply=_header(node)["model_written"] >= 0x10003, offsets_zero=not offsets
        )
        _commit(node, fields)
        return _done(node)


class Prediction(MlnetState):
    def parse_data(self, node):
        fields = _fields(node)
        header = _header(node)
        feature = string_at(node, fields.i32(), nullable=True)
        if header["loader"] == "MulticlassPredXfer":
            label = string_at(node, fields.i32(), nullable=True)
            score, predicted = "Score", "PredictedLabel"
            if header["model_written"] >= 0x10002:
                score = string_at(node, fields.i32(), nullable=True)
                predicted = string_at(node, fields.i32(), nullable=True)
            node._value["outputs"] = [name for name in (score, predicted) if name is not None]
            node._value["attributes"]["label_column"] = label
        else:
            node._value["outputs"] = ["Score"]
        if feature is not None:
            node._value["inputs"] = [feature]
        _commit(node, fields)
        return _done(node)


class Linear(MlnetState):
    def parse_data(self, node):
        fields = _fields(node)
        if fields.i32() != 4:
            raise pparse.UnsupportedFormatException("invalid ML.NET linear float width")
        bias = fields.span(4)
        features = fields.i32()
        indices = fields.count(4, 4)
        inds = fields.span(indices * 4)
        count = fields.count(4)
        if features <= 0 or indices >= features or count != indices and not (indices == 0 and count == features):
            raise pparse.UnsupportedFormatException("inconsistent ML.NET linear weight dimensions")
        weights = fields.span(4 * count)
        extra = (
            {"layout": "dense"}
            if count == features
            else {
                "layout": "sparse",
                "indices": _tensor(node, "indices", "I32", [indices], inds),
            }
        )
        node._value["tensors"].extend(
            [
                _tensor(node, "bias", "F32", [], bias),
                _tensor(node, "weights", "F32", [features], weights, **extra),
            ]
        )
        _commit(node, fields)
        return _done(node)


class Multiclass(MlnetState):
    def parse_data(self, node):
        fields = _fields(node)
        width, features, classes = fields.unpack("iii")
        if width != 4 or features <= 0 or classes <= 0:
            raise pparse.UnsupportedFormatException("invalid ML.NET multiclass dimensions")
        bias = fields.span(4 * classes)
        rows = fields.count(4, 8)
        starts = fields.span(4 * rows)
        columns = fields.count(4, 4)
        indices = fields.span(4 * columns)
        count = fields.count(4)
        if (
            rows == 0
            and (columns != 0 or count != features * classes)
            or rows != 0
            and (rows != classes + 1 or count != columns or count > features * classes)
        ):
            raise pparse.UnsupportedFormatException("inconsistent ML.NET multiclass weight dimensions")
        weights = fields.span(count * 4)
        extra = {"layout": "dense"}
        if rows:
            extra = {
                "layout": "csr",
                "row_starts": _tensor(node, "row_starts", "I32", [rows], starts),
                "indices": _tensor(node, "indices", "I32", [columns], indices),
            }
        node._value["tensors"].extend(
            [
                _tensor(node, "bias", "F32", [classes], bias),
                _tensor(node, "weights", "F32", [classes, features], weights, **extra),
            ]
        )
        _commit(node, fields)
        return _done(node)


class Tree(MlnetState):
    def parse_data(self, node):
        fields = _fields(node)
        value = node._value
        index = len(value["trees"])
        if index == value["tree_count"]:
            bias, initialization, options, features = fields.unpack("diii")
            value["attributes"].update(
                ensemble_bias=bias,
                feature_count=features,
                initialization=string_at(node, initialization, nullable=True),
                options=string_at(node, options, nullable=True),
            )
            if _header(node)["loader"] == "FastForestRegressionExec":  # RandomForestRegression.cs SaveCore
                enabled, samples = fields.unpack("Bi")
                if enabled != 1 or samples < 0:
                    raise pparse.UnsupportedFormatException("invalid FastForest quantile settings")
                value["attributes"]["quantile_sample_count"] = samples
            _commit(node, fields)
            return _done(node)
        (kind,) = fields.unpack("B")
        if kind not in TREE_KINDS:
            return _done(node, f"unhandled FastTree tree kind {kind}")
        layout = value["tree_format"]
        leaves, maximum, weight = fields.unpack("idd")
        if leaves < 1:
            raise pparse.UnsupportedFormatException("invalid FastTree leaf count")
        arrays = []
        for name in ("lte_child", "gt_child", "split_features"):
            count = fields.count(4)
            arrays.append((name, "I32", count, fields.span(count * 4)))
        if layout["categorical"]:
            categorical = fields.count(4)
            array = fields.span(categorical * 4)
            arrays.append(("categorical_nodes", "I32", categorical, array))
            for column in range(categorical):
                count = fields.count(4, 8)
                arrays.append((f"category_{column}", "I32", count, fields.span(count * 4)))
                arrays.append((f"category_range_{column}", "I32", 2, fields.span(8)))
        names = (
            ("thresholds", "U32"),
            ("raw_thresholds", "F32"),
            ("default_values", "F32"),
            ("leaf_values", "F64"),
            ("split_gain", "F64"),
            ("gain_pvalue", "F64"),
            ("previous_leaf_value", "F64"),
        )
        if TREE_KINDS[kind] == "quantile":  # InternalQuantileRegressionTree: sampled labels and their weights
            names += (("label_distribution", "F64"), ("instance_weights", "F64"))
        for name, dtype in names:
            width = WIDTHS[dtype]
            count = fields.count(width)
            if name == "leaf_values" and leaves > count:
                raise pparse.UnsupportedFormatException("FastTree leaf values do not cover declared leaves")
            arrays.append((name, dtype, count, fields.span(count * width)))
        value["tensors"].extend(
            _tensor(node, f"tree_{index}/{name}", dtype, [count], span) for name, dtype, count, span in arrays if count
        )
        value["trees"].append(
            {"index": index, "kind": TREE_KINDS[kind], "leaf_count": leaves, "max_output": maximum, "weight": weight}
        )
        _commit(node, fields)
        return pparse.AGAIN
