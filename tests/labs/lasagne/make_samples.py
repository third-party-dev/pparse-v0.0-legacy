"""Small pickles shaped like a ``nolearn.lasagne.NeuralNet``, written with stand-in classes.

Theano and Lasagne no longer install, so the classes here only borrow their module paths, class names and the
attributes observed on a real public model (see docs/formats/FORMAT-lasagne.md). Lab-only (numpy, joblib):
``python make_samples.py tests/data/lasagne``.
"""

import collections
import pickle
import sys
import types

import joblib
import numpy as np


def stand_in(module, name, base=object):
    parts = module.split(".")
    for end in range(1, len(parts) + 1):
        sys.modules.setdefault(".".join(parts[:end]), types.ModuleType(".".join(parts[:end])))
    cls = type(name, (base,), {"__module__": module})
    setattr(sys.modules[module], name, cls)
    return cls


NeuralNet = stand_in("nolearn.lasagne.base", "NeuralNet")
Layers = stand_in("nolearn.lasagne.base", "Layers", collections.OrderedDict)
InputLayer = stand_in("lasagne.layers.input", "InputLayer")
DenseLayer = stand_in("lasagne.layers.dense", "DenseLayer")
Shared = stand_in("theano.tensor.sharedvar", "TensorSharedVariable")
Container = stand_in("theano.gof.link", "Container")


def make(cls, **state):
    obj = cls()
    obj.__dict__.update(state)
    return obj


def shared(name, value):
    return make(Shared, name=name, container=make(Container, name=name, storage=[value]))


def network():
    source = make(InputLayer, name="input", shape=(None, 3), params=collections.OrderedDict())
    weights = shared("output.W", np.arange(6, dtype=np.float32).reshape(3, 2))
    bias = shared("output.b", np.array([0.5, -0.5], np.float64))
    params = collections.OrderedDict([(weights, {"trainable", "regularizable"}), (bias, {"trainable"})])
    output = make(
        DenseLayer, name="output", input_layer=source, input_shape=(None, 3), num_units=2, W=weights, b=bias,
        params=params,
    )
    return make(
        NeuralNet, max_epochs=1, update_learning_rate=0.01, train_history_=[{}],
        layers_=Layers([("input", source), ("output", output)]), _output_layer=output,
    )


out = sys.argv[1]
for protocol in (2, 4):
    with open(f"{out}/net-p{protocol}.pkl", "wb") as handle:
        pickle.dump(network(), handle, protocol=protocol)
joblib.dump(network(), f"{out}/net.joblib")
