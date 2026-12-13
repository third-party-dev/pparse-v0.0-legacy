"""Small model-config examples that require no model runtime."""

GRAPH = b"""# GraphDef-style config
node {
  name: "input"  op: "Placeholder"
  attr { key: "dtype" value: < type: DT_FLOAT > }
}
node: { name: "output", op: "Identity", input: ["input", "input:1"] }
versions < producer: 42 >
"""

CAFFE = b"""
name: "demo"
input: "data"
input_shape { dim: [1, 3, 16, 16] }
layer {
  name: "conv" type: "Convolution"
  bottom: "data" top: "features"
  convolution_param { num_output: 8 kernel_size: 3 }
}
"""

CAFFE2 = b"""
name: "demo"
external_input: "data"
op: < input: "data" output: "features" type: "Relu" >
external_output: "features"
"""
