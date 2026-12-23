"""Barracuda ``.nn``: tensors, layer graph and provenance."""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.view.base import View

_TYPES = (
    "0:Nop 1:Dense 2:MatMul 3:Dense3 20:Conv2D 21:DepthwiseConv2D 22:Conv2DTrans 23:Upsample2D 25:MaxPool2D "
    "26:AvgPool2D 27:GlobalMaxPool2D 28:GlobalAvgPool2D 29:Border2D 30:Conv3D 32:Conv3DTrans 33:Upsample3D "
    "35:MaxPool3D 36:AvgPool3D 37:GlobalMaxPool3D 38:GlobalAvgPool3D 39:Border3D 50:Activation 51:ScaleBias "
    "52:Normalization 53:LRN 60:Dropout 64:RandomNormal 65:RandomUniform 66:Multinomial 67:OneHot 68:TopKIndices "
    "69:TopKValues 70:NonZero 71:Range 72:RoiAlign 100:Add 101:Sub 102:Mul 103:Div 104:Pow 110:Min 111:Max "
    "112:Mean 120:ReduceL1 121:ReduceL2 122:ReduceLogSum 123:ReduceLogSumExp 124:ReduceMax 125:ReduceMean "
    "126:ReduceMin 127:ReduceProd 128:ReduceSum 129:ReduceSumSquare 140:Greater 141:GreaterEqual 142:Less "
    "143:LessEqual 144:Equal 145:LogicalOr 146:LogicalAnd 147:LogicalNot 148:LogicalXor 149:Where 150:Sign "
    "159:Pad 160:Pad2DReflect 161:Pad2DSymmetric 162:Pad2DEdge 163:ArgMax 164:ArgMin 199:ConstantOfShape "
    "200:Flatten 201:Reshape 202:Transpose 203:Squeeze 204:Unsqueeze 205:Gather 206:DepthToSpace "
    "207:SpaceToDepth 208:Expand 209:Resample2D 210:Concat 211:StridedSlice 212:Tile 213:Shape "
    "214:NonMaxSuppression 215:LSTM 216:ScatterND 255:Load"
)
_ACTIVATIONS = (
    "0:None 1:Relu 2:Softmax 3:Tanh 4:Sigmoid 5:Elu 6:Relu6 7:LeakyRelu 8:Selu 9:Swish 10:LogSoftmax 11:Softplus "
    "12:Softsign 13:PRelu 20:Hardmax 21:HardSigmoid 100:Abs 101:Neg 102:Ceil 103:Clip 104:Floor 105:Round "
    "110:Reciprocal 111:Sqrt 112:Pow 113:Exp 114:Log 200:Acos 201:Acosh 202:Asin 203:Asinh 204:Atan 205:Atanh "
    "206:Cos 207:Cosh 208:Sin 209:Sinh 210:Tan 211:Erf"
)


def _table(text: str) -> Dict[int, str]:
    return {int(k): v for k, v in (item.split(":") for item in text.split())}


TYPES = _table(_TYPES)
ACTIVATIONS = _table(_ACTIVATIONS)


class Barracuda(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.barracuda"
    RESULT_KEY = "barracuda"
    DEFAULT_NAME = "unnamed.nn"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def layers(self) -> List[Dict[str, Any]]:
        return self._value().get("layers", [])

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        return dict(version=value.get("version"), **value.get("trailer", {}))

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self._value().get("regions", [])]

    def tensors(self) -> List[Dict[str, Any]]:
        value = self._value()
        data, width = value.get("data", []), value.get("item_size", 4)
        records = []
        for layer in self.layers():
            for tensor in layer["tensors"]:
                index = len(records)
                records.append(
                    dict(
                        name=tensor["name"],
                        layer=layer["name"],
                        type="F16" if width == 2 else "F32" if width == 4 else None,
                        shape=list(tensor["shape"]),
                        offset=value["data_offset"] + tensor["offset"] * width if "data_offset" in value else None,
                        nbytes=tensor["length"] * width,
                        data=data[index] if index < len(data) else None,
                    )
                )
        return records

    def graph(self) -> Dict[str, Any]:
        value = self._value()
        produced: Dict[str, int] = {}
        constants = {t["name"] for layer in self.layers() if layer["type"] == 255 for t in layer["tensors"]}
        inputs = [item["name"] for item in value.get("inputs", [])]
        state_inputs = [memory["input"] for memory in value.get("memories", [])]
        nodes, edges, errors = [], [], []
        for index, layer in enumerate(self.layers()):
            op = TYPES.get(layer["type"], f"type{layer['type']}")
            attributes = {key: layer[key] for key in ("pads", "strides", "pool", "axis", "alpha", "beta")}
            if layer["activation"]:
                attributes["activation"] = ACTIVATIONS.get(layer["activation"], layer["activation"])
            for name in layer["inputs"]:
                if name in produced:
                    edges.append(dict(producer=produced[name], tensor=name, consumer=index))
                elif name not in constants and name not in inputs and name not in state_inputs:
                    errors.append(f"layer {layer['name']}: unknown input {name}")
            outputs = [t["name"] for t in layer["tensors"]] if layer["type"] == 255 else [layer["name"]]
            for name in outputs if layer["type"] != 255 else []:
                produced[name] = index
            nodes.append(
                dict(
                    index=index, name=layer["name"], op_type=op, inputs=list(layer["inputs"]), outputs=outputs,
                    initializers=[t["name"] for t in layer["tensors"]], attributes=attributes,
                )
            )
        return dict(
            nodes=nodes, edges=edges, errors=errors, inputs=inputs, outputs=list(value.get("outputs", [])),
            memories=[dict(memory) for memory in value.get("memories", [])],
        )
