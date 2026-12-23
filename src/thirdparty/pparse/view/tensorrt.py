"""TensorRT plan envelope, provenance and bounded byte ranges."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class TensorRT(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.tensorrt"
    RESULT_KEY = "tensorrt"
    DEFAULT_NAME = "unnamed.plan"

    @property
    def metadata(self):
        return self.root_node().value.get("metadata", {})

    def regions(self):
        return iter(self.root_node().value.get("regions", ()))

    def region_reader(self, region):
        data, base, size = source_window(self._extraction)
        start, length = region["offset"], region["length"]
        if size is None or not (0 <= start <= size and 0 <= length <= size - start):
            raise ValueError("TensorRT region is outside the extraction")
        return pparse.Range(data.open(base + start), length)


class TensorRTPayload(TensorRT):
    """Opt-in inspection of NGNE tensor metadata, the layers of the plan's tagged stream, and CUDA bundles."""

    PARSER_OPTIONS = {"inspect_payload": True, "inspect_nael": True}

    def graph(self):
        """Layers, tensors and connections from the plan's tagged stream, or None. Edges join producers to consumers.

        A tensor written by several layers is a concatenation done in place: each producer writes its slice. Layers are in
        execution order, so a consumer is joined only to the producers before it; which slice it reads is not decoded.
        """
        found = self.root_node().value.get("graph")
        if found is None:
            return None
        layers = found["layers"]
        producers = {}
        for layer in layers:
            for tensor in layer["outputs"]:
                producers.setdefault(tensor["name"], []).append(layer["index"])
        edges, consumed = [], set()
        for layer in layers:
            for tensor in layer["inputs"]:
                consumed.add(tensor["name"])
                edges.extend(
                    [source, layer["index"], tensor["name"]]
                    for source in producers.get(tensor["name"], [])
                    if source < layer["index"]
                )
        names = {tensor["name"] for layer in layers for tensor in layer["inputs"] + layer["outputs"]}
        weights = sum(blob["length"] for blob in found["blobs"])
        return {
            "layers": layers,
            "edges": edges,
            "inputs": sorted({t["name"] for layer in layers for t in layer["inputs"]} - set(producers)),
            "outputs": sorted(set(producers) - consumed),
            "coverage": {
                "complete": found["complete"],
                "layers": len(layers),
                "tensors": len(names),
                "connections": len(edges),
                "opaque_blob_bytes": weights,
                "layers_with_origins": sum(1 for layer in layers if layer.get("origins")),
                "gaps": {
                    "tensors": "names and two int lists per tensor; the second is the shape with negative symbolic sizes, "
                    "the first is not understood; data types are not located",
                    "connections": "complete for the layers found; for in-place concatenations the slice a consumer reads "
                    "is not decoded; layer kinds are raw object tags",
                    "weights": "revision 0 keeps weights and kernel code in one raw blob, ftrt plans in THGW; "
                    "no per-tensor table into either is located",
                },
            },
        }
