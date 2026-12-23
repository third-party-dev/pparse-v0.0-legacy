"""Graph and provenance views for Acuity JSON descriptions."""

from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.acuity.state import resolve
from thirdparty.pparse.view.base import View


def _plain(value):
    value = resolve(value)
    if not isinstance(value, (dict, list)):
        return value
    root = {} if isinstance(value, dict) else []
    pending = [(value, root)]
    while pending:
        source, target = pending.pop()
        entries = source.items() if isinstance(source, dict) else enumerate(source)
        for key, item in entries:
            item = resolve(item)
            if isinstance(item, (dict, list)):
                child = {} if isinstance(item, dict) else []
                pending.append((item, child))
                item = child
            if isinstance(target, dict):
                target[key] = item
            else:
                target.append(item)
    return root


class Acuity(View):
    PARSER_MODULE = 'thirdparty.pparse.lazy.acuity'
    RESULT_KEY = 'acuity'
    DEFAULT_NAME = 'model.json'

    def _document(self):
        return resolve(self.root_node().value['json'])

    def metadata(self):
        return _plain(self._document().get('MetaData', {}))

    def graph(self):
        layers = _plain(self._document()['Layers'])
        nodes, edges, errors = [], [], []
        producers = {}
        for index, (key, layer) in enumerate(layers.items()):
            if not isinstance(layer, dict):
                errors.append(f'layer {key!r} is not an object')
                continue
            outputs = layer.get('outputs', [])
            inputs = layer.get('inputs', [])
            if not isinstance(outputs, list) or not isinstance(inputs, list):
                errors.append(f'layer {key!r} has invalid ports')
                continue
            named_outputs = [f'@{key}:{port}' for port in outputs if isinstance(port, str)]
            for output in named_outputs:
                producers[output] = index
            nodes.append(dict(index=index, id=key, name=layer.get('name'), op_type=layer.get('op'),
                              inputs=inputs, outputs=named_outputs, attributes=layer.get('parameters', {})))
        for node in nodes:
            for name in node['inputs']:
                if not isinstance(name, str) or name not in producers:
                    errors.append(f"layer {node['id']!r} references missing output {name!r}")
                else:
                    edges.append(dict(producer=producers[name], tensor=name, consumer=node['index']))
        return dict(nodes=nodes, edges=edges, errors=errors,
                    inputs=[node['id'] for node in nodes if node['op_type'] == 'input'],
                    outputs=[node['id'] for node in nodes if node['op_type'] == 'output'])

    def regions(self):
        data = self._extraction.data()
        if not isinstance(data, pparse.FileData):
            return []
        path = Path(data.path()).with_suffix('.data')
        regions = []
        if path.is_file():
            regions.append(dict(kind='opaque', name='weight companion', offset=0, length=path.stat().st_size,
                                reference=path.name, evidence='Acuity companion naming convention'))
        else:
            regions.append(dict(kind='missing', name='weight companion', offset=None, length=None,
                                reference=path.name, evidence='Acuity companion naming convention'))
        prefix = path.stem + '_'
        for companion in sorted(path.parent.glob('*.quantize')):
            if (companion.stem == path.stem or companion.stem.startswith(prefix)) and companion.is_file():
                regions.append(dict(kind='opaque', name='quantization companion', offset=0,
                                    length=companion.stat().st_size, reference=companion.name,
                                    evidence='Acuity quantization companion naming convention'))
        return regions
