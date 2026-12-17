"""NNEF graph, quantization and lazy tensor companions."""

from pathlib import Path, PurePosixPath

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnef.state import references
from thirdparty.pparse.lazy.tar.container import TarContainer, entry_extraction
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.tar import Tar


def _tensor_path(label):
    if not isinstance(label, str) or not label:
        return None
    path = PurePosixPath(label.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in str(path) or "\0" in str(path) or str(path) == ".":
        return None
    return f"{path}.dat"


class Nnef(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.nnef"
    RESULT_KEY = "nnef"
    DEFAULT_NAME = "graph.nnef"

    def __init__(self, extraction=None, tolerant=True):
        super().__init__(extraction, tolerant)
        self._archive_members = {}

    def from_data(self, data, fname=None, recursion=None):
        self._archive_members = {}
        return super().from_data(data, fname, recursion)

    def open_fpath(self, fpath, recursion=None):
        path = Path(fpath)
        if path.is_dir():
            path = path / "graph.nnef"
        if not path.name.endswith((".tar", ".tgz", ".tar.gz")):
            return super().open_fpath(str(path), recursion)
        archive = Tar(tolerant=self.tolerant).open_compressed(str(path))
        graphs = []
        members = {}
        for entry in archive.entries():
            child = entry_extraction(archive._extraction, entry)
            if child is None:
                continue
            name = entry["path"].removeprefix("./")
            members[name] = child
            if PurePosixPath(name).name == "graph.nnef":
                graphs.append(name)
        if len(graphs) != 1:
            raise pparse.UnsupportedFormatException("expected one graph.nnef in the archive")
        graph = graphs[0]
        parent = graph[: -len("graph.nnef")]
        self._archive_members = {
            name[len(parent) :]: child for name, child in members.items() if name.startswith(parent)
        }
        self._extraction = members[graph]
        self.errors = list(archive.errors)
        try:
            self._parse(self._extraction, "graph", recursion)
        except pparse.EndOfDataException as exc:
            self._record(exc)
        except pparse.UnsupportedFormatException as exc:
            if not self.tolerant:
                raise
            self._record(exc)
        return self

    def _parse(self, source, encoding, recursion=None):
        root = source.results().get(self.RESULT_KEY)
        if root is None:
            factory = pparse.default_registry().parser(self.PARSER_MODULE)
            root = factory(encoding=encoding)(source, self.RESULT_KEY).new_result_root()
        root.load(recursion=recursion)
        return root.value

    def _companion(self, filename, encoding):
        if not filename:
            return None
        source = self._extraction
        group = source if isinstance(source, pparse.GroupExtraction) else None
        anchor = group.anchor() if group is not None else source
        parent = anchor.source()
        if not self._archive_members and parent is not None and "tar" in parent.results():
            # The scanner lists each tar directory separately. Nested variable labels
            # can refer to members outside the graph's own listing.
            container = TarContainer()
            entries = list(container.entries(parent))
            graph = next((entry for entry in entries if container.open_entry(parent, entry) is anchor), None)
            if graph is not None:
                prefix = graph.key["path"][: -len("graph.nnef")]
                self._archive_members = {
                    entry.key["path"][len(prefix) :]: container.open_entry(parent, entry)
                    for entry in entries
                    if entry.key["path"].startswith(prefix)
                }
        members = {**self._archive_members, **group.members()} if group is not None else self._archive_members
        child = members.get(filename)
        if child is None and members:
            matches = [value for key, value in members.items() if key.casefold() == filename.casefold()]
            child = matches[0] if len(matches) == 1 else None
        if child is not None:
            return self._parse(child, encoding)
        if self._archive_members:
            return None
        data, base, _ = source_window(anchor)
        if isinstance(data, pparse.FileData) and base == 0:
            folder = Path(data.path()).resolve().parent
            target = (folder / filename).resolve()
            if target.is_relative_to(folder) and target.is_file():
                return Nnef(tolerant=self.tolerant).open_fpath(target).root_node().value
        return None

    def quantization(self):
        root = self.root_node().value
        if root["format"] == "quant":
            return root.get("entries", {})
        if root["format"] != "graph":
            return {}
        quant = self._companion("graph.quant", "quant")
        return quant.get("entries", {}) if quant else {}

    def tensors(self):
        root = self.root_node().value
        if root["format"] == "dat":
            yield root
            return
        quantization = self.quantization()
        for op in root.get("nodes", []):
            if op["op_type"] != "variable" or len(op["outputs"]) != 1:
                continue
            name = op["outputs"][0]
            named = {arg["name"]: arg["value"] for arg in op["arguments"] if arg["name"] is not None}
            positional = [arg["value"] for arg in op["arguments"] if arg["name"] is None]
            shape = named.get("shape", positional[0] if positional else None)
            label = named.get("label", positional[1] if len(positional) > 1 else None)
            filename = _tensor_path(label)
            tensor = self._companion(filename, "dat")
            result = dict(
                name=name, label=label, data_file=filename, declared_shape=shape, quantization=quantization.get(name)
            )
            if tensor is None:
                result.update(
                    shape=shape,
                    data=None,
                    regions=[
                        dict(
                            kind="missing",
                            name="NNEF tensor companion",
                            reference=filename or label,
                            offset=None,
                            length=None,
                            evidence="Variable label in graph.nnef",
                        ),
                    ],
                )
            else:
                result.update(tensor, shape_mismatch=shape is not None and shape != tensor.get("shape"))
            yield result

    def graph(self):
        root = self.root_node().value
        if "nodes" not in root:
            return None
        producers = {}
        edges = []
        errors = []
        inputs = set(root["inputs"])
        for op in root["nodes"]:
            for arg in op["arguments"]:
                for tensor in references(arg["value"]):
                    if tensor in producers:
                        edges.append(dict(producer=producers[tensor], tensor=tensor, consumer=op["index"]))
                    elif tensor not in inputs:
                        errors.append(f"{op['index']}: missing producer of {tensor}")
            for output in op["outputs"]:
                if output in producers:
                    errors.append(f"multiple producers of {output}")
                producers[output] = op["index"]
        errors.extend(f"missing graph output {name}" for name in root["outputs"] if name not in producers)
        return {**root, "edges": edges, "errors": errors}

    def metadata(self):
        root = self.root_node().value
        return {key: root[key] for key in ("format", "version", "name", "extensions") if key in root}
