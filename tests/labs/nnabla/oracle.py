"""NNabla Phase B oracle. Run with the pinned upstream files in WORKDIR.

Requires PyYAML, Mako, protobuf, NumPy, h5py and protoc. The trusted Sony NNB
serializer runs with a small, already-resolved graph supplied by this script.
It does not load or run a model.
"""

import collections
import hashlib
import json
import re
import struct
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import h5py
import numpy as np
import yaml
from google.protobuf import descriptor_pb2, message_factory, text_format
from mako.template import Template


def compile_schema(directory):
    groups = yaml.safe_load((directory / "functions.yaml").read_text())
    functions = {key: value for group in groups.values() for key, value in group.items()}
    solvers = yaml.safe_load((directory / "solvers.yaml").read_text())
    schema = Template(filename=str(directory / "nnabla.proto.tmpl")).render(
        function_info=functions, solver_info=solvers
    )
    schema = schema.replace('syntax = "proto3";', 'syntax = "proto3";\n\npackage nnabla;')
    schema = "\n".join(line.rstrip() for line in schema.splitlines()) + "\n"
    (directory / "nnabla.proto").write_text(schema)
    subprocess.run(["protoc", "-I.", "--descriptor_set_out=nnabla.pb", "nnabla.proto"], cwd=directory, check=True)
    descriptors = descriptor_pb2.FileDescriptorSet.FromString((directory / "nnabla.pb").read_bytes())
    return message_factory.GetMessages(descriptors.file)["nnabla.NNablaProtoBuf"]


def export_nnb(directory):
    # Remove imports of the training framework and converter preprocessing. The
    # model below provides the already-resolved data consumed by execute().
    source = (directory / "nnb.py").read_text()
    source = re.sub(
        r"^(?:import nnabla\.utils\.converter|from \.(?:resolver|utils) import .*)\n", "", source, flags=re.M
    )
    # Supply the resolved buffer planner directly for the controlled graph.
    source = source.replace("        from .save_variable_buffer import save_variable_buffer\n", "")
    env = {
        "save_variable_buffer": lambda info: (info.sizes, {0: 0, 2: 1}),
        "revise_buffer_size": lambda info, settings: setattr(info, "sizes", [32, 32]),
    }
    exec(compile(source, "Sony nnb.py", "exec"), env)
    make = types.SimpleNamespace
    variables = [
        make(name=name, type=kind, shape=make(dim=[8]))
        for name, kind in (("x", "Buffer"), ("weight", "Parameter"), ("y", "Buffer"))
    ]
    function = make(type="Identity", name="copy", input=["x"], output=["y"])
    for version in (2, 3):
        for dtype in ("FLOAT32", "FIXED8_2"):
            exporter = env["NnbExporter"].__new__(env["NnbExporter"])
            exporter._info = make(
                _network=make(variable=variables, function=[function]),
                _input_variables=["x"],
                _output_variables=["y"],
                _parameters={"weight": make(data=[0, 1, 2, 3, 4, 5, 6, 7])},
                _generator_variables={},
                _function_info={"Identity": {}},
                sizes=[8, 8],
            )
            exporter._api_level_info = make(
                get_current_level=lambda: 44,
                get_function_list=lambda: ["Identity"],
                get_func_id=lambda name: 71,
                get_argument_code=lambda name: "",
            )
            exporter._nnb_version = version
            exporter._List = collections.namedtuple("List", ("size", "list_index"))
            exporter._memory_index = []
            exporter._memory_data = b""
            path = directory / f"v{version}-{dtype}.nnb"
            exporter.execute(path, None, None, [dtype])
            raw = path.read_bytes()
            version_api = struct.unpack_from("<II", raw)
            count, size = struct.unpack_from("<II", raw, 48)
            assert len(raw) == 56 + count * 4 + size
            print(path.name, version_api, count, size, len(raw), hashlib.sha256(raw).hexdigest())
    source = (directory / "network.h").read_text()
    groups = yaml.safe_load((directory / "functions.yaml").read_text())
    canonical = {details["snake_name"].upper(): name for group in groups.values() for name, details in group.items()}
    names = {
        int(number): canonical.get(re.sub(r"_\d+$", "", symbol), symbol)
        for symbol, number in re.findall(r"NN_FUNCTION_(\w+)\s*=\s*(\d+)", source)
    }
    (directory / "nnabla-nnb-ops.json").write_text(json.dumps(names, sort_keys=True, indent=2) + "\n")


def inspect_nnp(directory, message_type):
    with zipfile.ZipFile(directory / "lenet.nnp") as pack:
        structure = text_format.Parse(pack.read("network.nntxt").decode(), message_type())
        weights = message_type.FromString(pack.read("parameter.protobuf"))
        for info in pack.infolist():
            print(info.filename, info.compress_type, info.header_offset, info.file_size)
    print([(net.name, len(net.variable), len(net.function)) for net in structure.network])
    tensor_oracle = {}
    for record in weights.parameter:
        raw = np.asarray(record.data, dtype="<f4")
        assert np.prod(record.shape.dim) == raw.size
        payload_hash = hashlib.sha256(raw.tobytes()).hexdigest()
        tensor_oracle[record.variable_name] = {"shape": list(record.shape.dim), "sha256": payload_hash}
        print(record.variable_name, list(record.shape.dim), payload_hash)
    (directory / "lenet.oracle.json").write_text(json.dumps(tensor_oracle, indent=2) + "\n")
    # Equivalent HDF5 storage of two real parameter arrays, following Sony's
    # dataset and attribute convention. Store only this small lab vector.
    with h5py.File(directory / "parameter.h5", "w", libver="earliest") as hdf:
        for index, record in enumerate(weights.parameter[:2]):
            values = np.array(record.data, dtype="<f4").reshape(record.shape.dim)
            ds = hdf.create_dataset(record.variable_name, data=values)
            ds.attrs["index"] = index
            ds.attrs["need_grad"] = record.need_grad
    with h5py.File(directory / "parameter.h5", "r") as hdf:
        assert hdf["conv1/conv/W"].shape == (16, 1, 5, 5)


if __name__ == "__main__":
    workdir = Path(sys.argv[1])
    inspect_nnp(workdir, compile_schema(workdir))
    export_nnb(workdir)
