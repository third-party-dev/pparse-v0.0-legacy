"""ExecuTorch ET12 FlatBuffers and appended segment views."""

import struct
from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import EXECUTORCH_OPTIONS
from thirdparty.pparse.view.base import View

_DTYPES = {0: ('U8', 1), 1: ('I8', 1), 2: ('I16', 2), 3: ('I32', 4),
           4: ('I64', 8), 5: ('F16', 2), 6: ('F32', 4), 7: ('F64', 8),
           11: ('BOOL', 1), 12: ('I8', 1), 13: ('U8', 1), 14: ('I32', 4),
           15: ('BF16', 2), 27: ('U16', 2), 28: ('U32', 4), 29: ('U64', 8)}


def _value(value):
    return value.value if isinstance(value, pparse.Node) else value


def _get(value, name, default=None):
    return _value(_value(value).get(name, default))


class ExecuTorch(View):
    PARSER_MODULE = 'thirdparty.pparse.lazy.flatbuffers'
    RESULT_KEY = 'flatbuffers'
    DEFAULT_NAME = 'model.pte'
    PARSER_OPTIONS = EXECUTORCH_OPTIONS

    def from_data(self, data, fname=None, recursion=None):
        """Bound FlatBuffer reads to program_size before following references."""
        self._whole_data = data
        reader = data.open()
        head = reader.peek(32)
        if head[8:12] != b'eh00':
            return super().from_data(data, fname, recursion)
        self.errors = []
        if len(head) < 32:
            self._record(pparse.EndOfDataException('incomplete ExecuTorch extended header'))
            return self
        header_length, program_size, base = struct.unpack_from('<IQQ', head, 12)
        size = data.length
        if (header_length < 24 or program_size < 8 + header_length
                or (base and (base < program_size or (size is not None and base > size)))):
            error = pparse.UnsupportedFormatException('invalid ExecuTorch program or segment range')
            self._record(error)
            if not self.tolerant:
                raise error
            return self
        if size is not None and program_size > size:
            self._record(pparse.EndOfDataException('incomplete ExecuTorch program'))
            return self
        self._extraction = pparse.BytesExtraction(name=fname or self.DEFAULT_NAME,
                                                  reader=pparse.Range(data.open(), program_size))
        try:
            factory = pparse.default_registry().parser(self.PARSER_MODULE)
            parser = factory(**self.parser_options(fname or self.DEFAULT_NAME))(self._extraction, self.RESULT_KEY)
            parser.new_result_root().load(recursion=recursion)
            self._after_load()
        except pparse.EndOfDataException as error:
            self._record(error)
        except Exception as error:
            self._record(error)
            if not self.tolerant:
                raise
        return self

    def _after_load(self):
        reader = self._extraction.open()
        head = reader.peek(40)
        if len(head) < 8:
            raise pparse.EndOfDataException('incomplete ExecuTorch header')
        if head[4:8] != b'ET12':
            raise pparse.UnsupportedFormatException('not an ET12 program')
        self.header = None
        if head[8:12] == b'eh00':
            if len(head) < 32:
                raise pparse.EndOfDataException('incomplete ExecuTorch extended header')
            length, program_size, base = struct.unpack_from('<IQQ', head, 12)
            if length < 24:
                raise pparse.UnsupportedFormatException('invalid ExecuTorch header length')
            if length >= 32 and len(head) < 40:
                raise pparse.EndOfDataException('incomplete ExecuTorch extended header')
            data_size = struct.unpack_from('<Q', head, 32)[0] if length >= 32 else None
            size = reader.data().length
            if (program_size < 8 + length or (size is not None and program_size > size)
                    or (base and (base < program_size or (size is not None and base > size)))
                    or (data_size is not None and base and size is not None and data_size > size - base)):
                raise pparse.UnsupportedFormatException('invalid ExecuTorch program or segment range')
            self.header = dict(length=length, program_size=program_size, segment_base=base, data_size=data_size)
        self.program = self.root_node().value['root_table'].value

    def segments(self):
        base = self.header['segment_base'] if self.header else 0
        size = self._extraction.open().data().length
        result = []
        for index, item in enumerate(_get(self.program, 'segments', []) or []):
            offset, length = _get(item, 'offset', 0), _get(item, 'size', 0)
            data_size = self.header['data_size'] if self.header else None
            if (not base or (size is not None and (base + offset > size or length > size - base - offset))
                    or (data_size is not None and (offset > data_size or length > data_size - offset))):
                raise ValueError('ExecuTorch segment outside file')
            result.append(dict(index=index, offset=base + offset, length=length))
        return result

    def tensors(self):
        buffers = _get(self.program, 'constant_buffer', []) or []
        segments = self.segments()
        constant = _get(self.program, 'constant_segment')
        offsets = list(_get(constant, 'offsets', []) or []) if constant else []
        seg_index = _get(constant, 'segment_index', 0) if constant else 0
        for plan_index, plan in enumerate(_get(self.program, 'execution_plan', []) or []):
            for index, value in enumerate(_get(plan, 'values', []) or []):
                entry = _value(value).get('val_type')
                if not isinstance(entry, pparse.Node) or entry.ctx().type_desc().get('name', '').split('.')[-1] != 'Tensor':
                    continue
                tensor = entry.value
                shape = list(_get(tensor, 'sizes', []) or [])
                dtype, width = _DTYPES.get(_get(tensor, 'scalar_type', 0), (None, None))
                if any(dim < 0 for dim in shape):
                    raise ValueError('negative ExecuTorch tensor dimension')
                nbytes = prod(shape) * width if width is not None else None
                buffer_index = _get(tensor, 'data_buffer_idx', 0)
                record = dict(plan=plan_index, index=index, name=None, shape=shape, type=dtype,
                              dtype_id=_get(tensor, 'scalar_type', 0), nbytes=nbytes, data=None, offset=None)
                extra = _get(tensor, 'extra_tensor_info')
                if extra:
                    record['name'] = _get(extra, 'fully_qualified_name')
                if buffer_index and offsets:
                    if seg_index >= len(segments) or buffer_index >= len(offsets):
                        raise ValueError('invalid ExecuTorch constant index')
                    segment = segments[seg_index]
                    start = offsets[buffer_index]
                    end = offsets[buffer_index + 1] if buffer_index + 1 < len(offsets) else segment['length']
                    if start > end or end > segment['length'] or (nbytes is not None and nbytes > end - start):
                        raise ValueError('invalid ExecuTorch tensor range')
                    record['offset'] = segment['offset'] + start
                    record['stored_nbytes'] = end - start
                elif buffer_index and buffer_index < len(buffers):
                    record['data'] = _value(buffers[buffer_index]).get('storage')
                yield record

    def graph(self):
        plans = []
        for plan in _get(self.program, 'execution_plan', []) or []:
            values = _get(plan, 'values', []) or []
            operators = _get(plan, 'operators', []) or []
            delegates = _get(plan, 'delegates', []) or []
            chains = []
            errors = []
            for chain in _get(plan, 'chains', []) or []:
                instructions = []
                for instruction in _get(chain, 'instructions', []) or []:
                    args = _value(instruction).get('instr_args_type')
                    if not isinstance(args, pparse.Node):
                        continue
                    kind = args.ctx().type_desc().get('name', '').split('.')[-1]
                    data = args.value
                    record = dict(kind=kind, args=list(_get(data, 'args', []) or []))
                    if kind == 'KernelCall':
                        op_index = _get(data, 'op_index', 0)
                        record['operator'] = _get(operators[op_index], 'name') if 0 <= op_index < len(operators) else None
                        if record['operator'] is None:
                            errors.append(f'invalid operator index {op_index}')
                    elif kind == 'DelegateCall':
                        delegate_index = _get(data, 'delegate_index', 0)
                        record['delegate'] = (_get(delegates[delegate_index], 'id')
                                              if 0 <= delegate_index < len(delegates) else None)
                        if record['delegate'] is None:
                            errors.append(f'invalid delegate index {delegate_index}')
                    elif kind == 'MoveCall':
                        record.update(move_from=_get(data, 'move_from', 0), move_to=_get(data, 'move_to', 0))
                    elif kind == 'JumpFalseCall':
                        record.update(condition=_get(data, 'cond_value_index', 0),
                                      destination=_get(data, 'destination_instruction', 0))
                    elif kind == 'FreeCall':
                        record['value_index'] = _get(data, 'value_index', 0)
                    for argument in record['args']:
                        if argument < 0 or argument >= len(values):
                            errors.append(f'invalid value index {argument}')
                    instructions.append(record)
                chains.append(dict(inputs=list(_get(chain, 'inputs', []) or []),
                                   outputs=list(_get(chain, 'outputs', []) or []), instructions=instructions))
            plans.append(dict(name=_get(plan, 'name'), value_count=len(values),
                              inputs=list(_get(plan, 'inputs', []) or []),
                              outputs=list(_get(plan, 'outputs', []) or []), chains=chains, errors=errors))
        return dict(plans=plans)

    def tensor_data(self, record):
        """Load a constant tensor's proven bytes on demand."""
        if record['data'] is not None:
            data = bytes(_value(record['data']))
        elif record['offset'] is not None and record['nbytes'] is not None:
            reader = self._whole_data.open()
            reader.seek(record['offset'])
            data = reader.read(record['nbytes'])
        else:
            return None
        if record['nbytes'] is not None and len(data) < record['nbytes']:
            raise ValueError('truncated ExecuTorch tensor data')
        return data[:record['nbytes']] if record['nbytes'] is not None else data

    def delegates(self):
        """Describe backend payloads without interpreting their contents."""
        segments = self.segments()
        inline = _get(self.program, 'backend_delegate_data', []) or []
        for plan_index, plan in enumerate(_get(self.program, 'execution_plan', []) or []):
            for index, delegate in enumerate(_get(plan, 'delegates', []) or []):
                processed = _get(delegate, 'processed') or {}
                location, data_index = _get(processed, 'location', 0), _get(processed, 'index', 0)
                item = dict(plan=plan_index, index=index, backend=_get(delegate, 'id'),
                            location=location, data_index=data_index, offset=None, length=None, data=None)
                if location == 1:
                    if data_index >= len(segments):
                        raise ValueError('invalid ExecuTorch delegate segment index')
                    item.update(offset=segments[data_index]['offset'], length=segments[data_index]['length'])
                elif location == 0:
                    if data_index >= len(inline):
                        raise ValueError('invalid ExecuTorch inline delegate index')
                    item['data'] = _value(inline[data_index]).get('data')
                else:
                    raise ValueError('unknown ExecuTorch delegate location')
                yield item

    def regions(self):
        return [dict(kind='opaque', name=f"segment_{s['index']}", offset=s['offset'], length=s['length'],
                     evidence='ExecuTorch DataSegment') for s in self.segments()]
