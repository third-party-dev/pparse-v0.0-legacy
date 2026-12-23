#!/usr/bin/env python3
"""Write the small PyTorch files in tests/data/pytorch and their oracles (needs CPU PyTorch; never used by pparse).

    python make_samples.py ../../data/pytorch           # eager files and torch.export (made with 2.16.0+cpu)
    python make_samples.py ../../data/pytorch script    # TorchScript and mobile files (made with 2.7.1+cpu)

``NAME.oracle.json`` maps every tensor of ``NAME`` to its dtype, shape and the SHA-256 of its elements in C order.
"""

import collections
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../../data/pytorch")


def digest(tensor):
    if tensor.is_quantized:
        tensor = tensor.int_repr()
    tensor = tensor.detach().resolve_conj().resolve_neg().contiguous().clone()
    return hashlib.sha256(bytes(tensor.untyped_storage())).hexdigest()


def describe(tensors):
    out = {}
    for name, tensor in tensors.items():
        out[name] = {"dtype": str(tensor.dtype).split(".")[-1], "shape": list(tensor.shape), "sha256": digest(tensor)}
    return out


def oracle(name, tensors, **more):
    (OUT / f"{name}.oracle.json").write_text(json.dumps({"torch": torch.__version__, "tensors": describe(tensors), **more}, indent=1) + "\n")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 3, padding=1)
        self.register_buffer("scale", torch.tensor([2.0, 3.0]))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.conv(x)) * self.scale.view(1, -1, 1, 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Block()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2, 3)

    def forward(self, x):
        y = torch.flatten(self.pool(self.first(x)), 1)
        return torch.softmax(self.head(y), dim=-1)


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)

    def forward(self, x, flag: bool):
        if flag:
            y = self.a(x)
        else:
            y = x + torch.ones(4)
        for _ in range(2):
            y = torch.relu(y)
        return y


def script(model):
    model.eval()
    # TorchScript, with branches and a tensor constant.
    scripted = torch.jit.script(model)
    scripted.save(str(OUT / "script.pt"), _extra_files={"note.txt": "extra text"})
    oracle("script.pt", scripted.state_dict(), nodes=sorted(n.kind() for n in scripted.inlined_graph.nodes()))
    torch.jit.trace(model, torch.ones(1, 1, 4, 4)).save(str(OUT / "traced.pt"))
    branch = torch.jit.script(Branch().eval())
    branch.save(str(OUT / "branch.pt"))
    oracle("branch.pt", branch.state_dict())
    branch._save_for_lite_interpreter(str(OUT / "lite.ptl"))
    oracle("lite.ptl", branch.state_dict())
    scripted._save_for_lite_interpreter(str(OUT / "lite_fb.ptl"), _use_flatbuffer=True)
    oracle("lite_fb.ptl", scripted.state_dict())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    if len(sys.argv) > 2 and sys.argv[2] == "script":  # PyTorch 2.16 has no torch.jit.script any more
        return script(Net())
    base = torch.arange(24, dtype=torch.float32)

    # Views: offset, transposed, strided, expanded, two names of one tensor, two views of one storage, empty, scalar.
    tied = base[2:8].reshape(2, 3)
    views = collections.OrderedDict(
        plain=base.reshape(4, 6), offset=tied, transposed=base.reshape(4, 6).t(), strided=base[::3],
        expanded=torch.tensor([[1.0], [2.0]]).expand(2, 4), tied=tied, empty=torch.empty(0, 3), scalar=torch.tensor(5.0),
        conj=torch.tensor([1 + 2j, 3 - 4j]).conj(),
    )
    torch.save(views, OUT / "views.pt")
    oracle("views.pt", views)
    torch.save(views, OUT / "views_legacy.pt", _use_new_zipfile_serialization=False)
    oracle("views_legacy.pt", views)

    # Every dtype this PyTorch can save.
    raw = torch.arange(1, 33, dtype=torch.uint8)
    dtypes = collections.OrderedDict()
    for name in sorted(n for n in dir(torch) if isinstance(getattr(torch, n), torch.dtype)):
        dtype = getattr(torch, name)
        if name.startswith("q") or str(dtype) != f"torch.{name}":
            continue
        try:
            width = dtype.itemsize
            storage = raw[: width * 2].clone().untyped_storage()
            if dtype == torch.bool:
                value = torch.tensor([True, False])
            else:
                value = torch.empty(0, dtype=dtype).set_(storage, 0, (2,), (1,))
            torch.save({name: value}, OUT / "probe.tmp")
            dtypes[name] = value
        except Exception as error:  # noqa: BLE001 (the message is the evidence)
            print("cannot save", name, str(error)[:100])
    (OUT / "probe.tmp").unlink(missing_ok=True)
    torch.save(dtypes, OUT / "dtypes.pt")
    oracle("dtypes.pt", dtypes)

    per_tensor = torch.quantize_per_tensor(torch.arange(6.0).reshape(2, 3), 0.5, 3, torch.quint8)
    per_channel = torch.quantize_per_channel(
        torch.arange(6.0).reshape(2, 3), torch.tensor([0.5, 0.25]), torch.tensor([1, 2]), 0, torch.qint8
    )
    sparse = torch.tensor([[0.0, 1.0], [2.0, 0.0]]).to_sparse()
    csr = torch.tensor([[0.0, 1.0], [2.0, 0.0]]).to_sparse_csr()
    odd = {"per_tensor": per_tensor, "per_channel": per_channel, "sparse": sparse, "csr": csr, "param": nn.Parameter(torch.ones(2))}
    torch.save(odd, OUT / "layouts.pt")
    oracle("layouts.pt", {"per_tensor": per_tensor, "per_channel": per_channel, "param": odd["param"],
                          "sparse.indices": sparse.indices(), "sparse.values": sparse.values(),
                          "csr.crow_indices": csr.crow_indices(), "csr.col_indices": csr.col_indices(), "csr.values": csr.values()})

    # A training checkpoint: model, optimizer, plain metadata. Protocols 2 (default) and 4.
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.ones(1, 1, 4, 4)).sum().backward()
    optimizer.step()
    checkpoint = {"epoch": 3, "arch": "tiny", "loss": 0.25, "best": None, "model_state_dict": model.state_dict(),
                  "optimizer_state_dict": optimizer.state_dict(), "shape": torch.Size([1, 1, 4, 4]), "dtype": torch.float16}
    names = {f"model_state_dict.{k}": v for k, v in model.state_dict().items()}
    for index, state in optimizer.state_dict()["state"].items():
        names.update({f"optimizer_state_dict.state.{index}.{k}": v for k, v in state.items()})
    torch.save(checkpoint, OUT / "checkpoint.pt")
    oracle("checkpoint.pt", names)
    torch.save(checkpoint, OUT / "checkpoint_p4.pt", pickle_protocol=4)
    oracle("checkpoint_p4.pt", names)

    # A whole pickled module, zip and legacy (the legacy stream embeds the classes' source text).
    model.zero_grad(set_to_none=True)
    torch.save(model, OUT / "module.pt")
    oracle("module.pt", model.state_dict(), modules={n: type(m).__name__ for n, m in model.named_modules()})
    torch.save(model, OUT / "module_legacy.pt", _use_new_zipfile_serialization=False)
    oracle("module_legacy.pt", model.state_dict())

    # torch.export archive.
    program = torch.export.export(copy.deepcopy(model), (torch.ones(1, 1, 4, 4),))
    torch.export.save(program, OUT / "export.pt2")
    nodes = [(n.op, str(n.target), n.name) for n in program.graph.nodes]
    oracle("export.pt2", program.state_dict, nodes=nodes)


main()
