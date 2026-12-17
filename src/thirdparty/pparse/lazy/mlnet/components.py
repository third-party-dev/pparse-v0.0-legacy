"""Versioned ML.NET component bodies verified in FORMAT-mlnet.md."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window

from .meta import Fields, region, string_at
from .state import Bytes, Complete, MlnetState

PAIRS = {"CopyTransform", "KeyToValueTransform", "TermTransform"}
LINEAR = {"LinearRegressionExec", "Linear2CExec", "PoissonRegressionExec"}
MULTICLASS = {"MulticlassLinear", "MultiClassLRExec"}
PREDICTION = {"RegressionPredXfer", "MulticlassPredXfer"}
WIDTHS = {"F32": 4, "F64": 8, "I32": 4, "U32": 4}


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
        ):
            fields = _fields(node)
            count = fields.count(8, 0)
            node._value.update(count=count, columns=[])
            _commit(node, fields)
            ctx._next_state(Columns)
        elif loader in PREDICTION and version in (0x10001, 0x10002):
            ctx._next_state(Prediction)
        elif loader in LINEAR and version in (0x10001, 0x20001, 0x20002):
            ctx._next_state(Linear)
        elif loader in MULTICLASS and version in (0x10001, 0x10002):
            ctx._next_state(Multiclass)
        elif loader == "FastTreeRegressionExec" and version == 0x10005:
            fields = _fields(node)
            if fields.i32() != 4:
                raise pparse.UnsupportedFormatException("invalid ML.NET FastTree float width")
            count = fields.count(21, 20)
            node._value.update(tree_count=count, trees=[])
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
            _commit(node, fields)
            return _done(node)
        (kind,) = fields.unpack("B")
        if kind != 0:
            return _done(node, f"unhandled FastTree tree kind {kind}")
        leaves, maximum, weight = fields.unpack("idd")
        if leaves < 1:
            raise pparse.UnsupportedFormatException("invalid FastTree leaf count")
        arrays = []
        for name in ("lte_child", "gt_child", "split_features"):
            count = fields.count(4)
            arrays.append((name, "I32", count, fields.span(count * 4)))
        categorical = fields.count(4)
        array = fields.span(categorical * 4)
        arrays.append(("categorical_nodes", "I32", categorical, array))
        for column in range(categorical):
            count = fields.count(4, 8)
            arrays.append((f"category_{column}", "I32", count, fields.span(count * 4)))
            arrays.append((f"category_range_{column}", "I32", 2, fields.span(8)))
        for name, dtype in (
            ("thresholds", "U32"),
            ("raw_thresholds", "F32"),
            ("default_values", "F32"),
            ("leaf_values", "F64"),
            ("split_gain", "F64"),
            ("gain_pvalue", "F64"),
            ("previous_leaf_value", "F64"),
        ):
            width = WIDTHS[dtype]
            count = fields.count(width)
            if name == "leaf_values" and leaves > count:
                raise pparse.UnsupportedFormatException("FastTree leaf values do not cover declared leaves")
            arrays.append((name, dtype, count, fields.span(count * width)))
        value["tensors"].extend(
            _tensor(node, f"tree_{index}/{name}", dtype, [count], span) for name, dtype, count, span in arrays if count
        )
        value["trees"].append({"index": index, "leaf_count": leaves, "max_output": maximum, "weight": weight})
        _commit(node, fields)
        return pparse.AGAIN
