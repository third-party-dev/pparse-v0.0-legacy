"""Independent stdlib walker for MLIR bytecode (Phase B research tool).

Not part of pparse. Decodes the container, the string, dialect, attr/type
offset, resource, properties sections, the builtin dialect's custom
attribute/type encodings and the IR section, and checks that every span
tiles. Prints a JSON report per file.

usage: python3 -I walk.py FILE.mlirbc [...]
"""

import json
import struct
import sys

SECTION_NAMES = {
    0: 'string', 1: 'dialect', 2: 'attr_type', 3: 'attr_type_offset',
    4: 'ir', 5: 'resource', 6: 'resource_offset', 7: 'dialect_version',
    8: 'properties',
}


class Bad(Exception):
    pass


class R:
    def __init__(self, data, base=0):
        self.d = data
        self.p = 0
        self.base = base  # absolute file offset of d[0]

    def left(self):
        return len(self.d) - self.p

    def byte(self):
        if self.p >= len(self.d):
            raise Bad('eof')
        b = self.d[self.p]
        self.p += 1
        return b

    def bytes(self, n):
        if n < 0 or n > self.left():
            raise Bad(f'length {n} past end ({self.left()} left)')
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def varint(self):
        first = self.byte()
        if first & 1:
            return first >> 1
        if first == 0:
            return struct.unpack('<Q', self.bytes(8))[0]
        n = (first & -first).bit_length()  # trailing zeros + 1 = total bytes
        rest = self.bytes(n - 1)
        value = first | int.from_bytes(rest, 'little') << 8
        return value >> n

    def svarint(self):
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def cstr(self):
        end = self.d.find(b'\0', self.p)
        if end < 0:
            raise Bad('no NUL')
        s = self.d[self.p:end]
        self.p = end + 1
        return s.decode('utf-8', 'replace')

    def align(self, a, absolute=True):
        if a & (a - 1) or a == 0:
            raise Bad(f'alignment {a} not pow2')
        pad = 0
        while ((self.base + self.p) if absolute else self.p) & (a - 1):
            if self.byte() != 0xCB:
                raise Bad('pad byte not 0xCB')
            pad += 1
        return pad


def section(r):
    start = r.base + r.p
    idf = r.byte()
    sid, has_align = idf & 0x7F, bool(idf & 0x80)
    length = r.varint()
    align = pad = None
    if has_align:
        align = r.varint()
        pad = r.align(align)
    data_off = r.base + r.p
    data = r.bytes(length)
    return {
        'id': sid, 'name': SECTION_NAMES.get(sid, f'unknown{sid}'),
        'header_offset': start, 'offset': data_off, 'length': length,
        'align': align, 'pad': pad,
    }, data


def walk(path):
    raw = open(path, 'rb').read()
    rep = {'file': path, 'size': len(raw)}
    r = R(raw)
    if r.bytes(4) != b'ML\xefR':
        raise Bad('magic')
    rep['version'] = version = r.varint()
    rep['producer'] = r.cstr()
    rep['header_end'] = r.p
    secs = {}
    rep['sections'] = []
    while r.left():
        info, data = section(r)
        if info['id'] in secs:
            info['duplicate'] = True
        secs[info['id']] = (info, data)
        rep['sections'].append(info)
    rep['tiles'] = r.p == len(raw)

    # string section: count, then sizes (in reverse), then data
    info, data = secs[0]
    sr = R(data, info['offset'])
    n = sr.varint()
    sizes = [sr.varint() for _ in range(n)]
    sizes.reverse()  # sizes stored last-string-first
    off = sr.p
    strings = []
    for size in sizes:
        s = data[off:off + size]
        if not s.endswith(b'\0'):
            raise Bad('string not NUL terminated')
        strings.append(s[:-1].decode('utf-8', 'replace'))
        off += size
    rep['strings'] = strings
    rep['string_table_tiles'] = off == len(data)

    # dialect section
    info, data = secs[1]
    dr = R(data, info['offset'])
    ndial = dr.varint()
    dialects = []
    for _ in range(ndial):
        if version < 1:
            dialects.append({'name': strings[dr.varint()]})
            continue
        v = dr.varint()
        d = {'name': strings[v >> 1]}
        if v & 1:
            vinfo, vdata = section(dr)
            d['version_section'] = vinfo
            d['version_bytes'] = vdata.hex()
        dialects.append(d)
    nops = dr.varint() if version >= 4 else None
    opnames = []
    while dr.left():
        di = dr.varint()
        cnt = dr.varint()
        for _ in range(cnt):
            v = dr.varint()
            if version >= 5:
                opnames.append({'name': dialects[di]['name'] + '.' + strings[v >> 1],
                                'registered': bool(v & 1)})
            else:
                opnames.append({'name': dialects[di]['name'] + '.' + strings[v]})
    rep['dialects'] = dialects
    rep['op_names'] = opnames
    rep['op_name_count_field'] = nops

    # attr/type offset section -> entries tiling the attr_type section
    info, data = secs[3]
    orr = R(data, info['offset'])
    nattr, ntype = orr.varint(), orr.varint()
    entries = {'attr': [], 'type': []}
    cur = 0
    for kind, total in (('attr', nattr), ('type', ntype)):
        while len(entries[kind]) < total:
            di = orr.varint()
            cnt = orr.varint()
            for _ in range(cnt):
                v = orr.varint()
                entries[kind].append({'dialect': dialects[di]['name'],
                                      'custom': bool(v & 1),
                                      'offset': cur, 'size': v >> 1})
                cur += v >> 1
    at_info, at_data = secs[2]
    rep['attr_type_tiles'] = cur == at_info['length'] and orr.left() == 0
    rep['num_attrs'], rep['num_types'] = nattr, ntype

    # resources
    resources = []
    if 6 in secs:
        info, data = secs[6]
        ro = R(data, info['offset'])
        rinfo, rdata = secs.get(5, ({'offset': 0, 'length': 0}, b''))
        rr = R(rdata, rinfo['offset'])
        groups = []
        next_ext = ro.varint()
        for _ in range(next_ext):
            groups.append(('external', strings[ro.varint()]))
        gi = 0
        while ro.left():
            if gi < len(groups):
                kind, owner = groups[gi]
            else:
                kind, owner = 'dialect', dialects[ro.varint()]['name']
            gi += 1
            nres = ro.varint()
            for _ in range(nres):
                key = strings[ro.varint()]
                size = ro.varint()
                rk = ro.byte()
                ent = {'group': kind, 'owner': owner, 'key': key,
                       'kind': {0: 'blob', 1: 'bool', 2: 'string'}.get(rk, rk),
                       'entry_offset': rr.base + rr.p, 'entry_size': size}
                er = R(rr.bytes(size), rr.base + rr.p - size)
                if rk == 0 and size:
                    ent['blob_align'] = er.varint()
                    ent['blob_size'] = er.varint()
                    ent['blob_pad'] = er.align(ent['blob_align'])
                    ent['blob_offset'] = er.base + er.p
                    ent['blob_head'] = er.bytes(ent['blob_size'])[:16].hex()
                elif rk == 1 and size:
                    ent['value'] = er.byte()
                elif rk == 2 and size:
                    ent['value'] = strings[er.varint()]
                ent['entry_tiles'] = er.left() == 0
                resources.append(ent)
        rep['resource_tiles'] = rr.left() == 0
    rep['resources'] = resources

    # properties section
    if 8 in secs:
        info, data = secs[8]
        pr = R(data, info['offset'])
        cnt = pr.varint()
        props = []
        for _ in range(cnt):
            size = pr.varint()
            props.append({'offset': pr.base + pr.p, 'size': size,
                          'hex': pr.bytes(size).hex()})
        rep['properties'] = props
        rep['properties_tiles'] = pr.left() == 0

    ctx = {'strings': strings, 'entries': entries, 'at_data': at_data,
           'at_base': at_info['offset'], 'dialects': dialects, 'resources':
           resources, 'cache': {}}
    rep['attrs'] = [decode_entry(ctx, 'attr', i) for i in range(nattr)]
    rep['types'] = [decode_entry(ctx, 'type', i) for i in range(ntype)]

    # IR section
    info, data = secs[4]
    ir = R(data, info['offset'])
    rep['ir'] = ir_walk(ir, version, opnames, ctx, secs)
    rep['ir_tiles'] = ir.left() == 0
    return rep


def decode_entry(ctx, kind, i, depth=0):
    key = (kind, i)
    if key in ctx['cache']:
        return ctx['cache'][key]
    if depth > 32:
        return '<depth>'
    e = ctx['entries'][kind][i]
    data = ctx['at_data'][e['offset']:e['offset'] + e['size']]
    r = R(data, ctx['at_base'] + e['offset'])
    ctx['cache'][key] = f'<pending {kind} {i}>'
    out = {'dialect': e['dialect'], 'abs_offset': r.base, 'size': e['size']}
    if not e['custom']:
        out['asm'] = r.cstr()
    elif e['dialect'] == 'builtin':
        try:
            out.update((builtin_type if kind == 'type' else builtin_attr)(r, ctx, depth))
        except Bad as exc:
            out['error'] = str(exc)
        out['consumed'] = r.p
    else:
        out['raw'] = data.hex()
    ctx['cache'][key] = out
    return out


def ref(ctx, r, kind, depth):
    i = r.varint()
    v = decode_entry(ctx, kind, i, depth + 1)
    return {'#': i, **v} if isinstance(v, dict) else v


def short(v):
    if isinstance(v, dict):
        return v.get('asm') or v.get('t') or v.get('a') or str(v)
    return v


BUILTIN_SIMPLE_TYPES = {
    1: 'index', 3: 'bf16', 4: 'f16', 5: 'f32', 6: 'f64', 7: 'f80', 8: 'f128',
    12: 'none', 21: 'tf32', 22: 'f8E5M2', 23: 'f8E4M3', 24: 'f8E4M3FN',
    25: 'f8E5M2FNUZ', 26: 'f8E4M3FNUZ', 27: 'f8E4M3B11FNUZ', 28: 'f8E3M4',
    29: 'f4E2M1FN', 30: 'f6E2M3FN', 31: 'f6E3M2FN', 32: 'f8E8M0FNU',
    33: 'token',
}


def builtin_type(r, ctx, depth):
    code = r.varint()
    if code in BUILTIN_SIMPLE_TYPES:
        return {'code': code, 't': BUILTIN_SIMPLE_TYPES[code]}
    if code == 0:
        ws = r.varint()
        return {'code': code, 't': ['i', 'si', 'ui', 'ui'][ws & 3] + str(ws >> 2)}
    if code == 2:
        ins = [short(ref(ctx, r, 'type', depth)) for _ in range(r.varint())]
        outs = [short(ref(ctx, r, 'type', depth)) for _ in range(r.varint())]
        return {'code': code, 't': f'({", ".join(ins)}) -> ({", ".join(outs)})'}
    if code in (13, 14, 19):
        enc = ref(ctx, r, 'attr', depth) if code == 14 else None
        shape = [r.svarint() for _ in range(r.varint())]
        el = short(ref(ctx, r, 'type', depth))
        name = 'vector' if code == 19 else 'tensor'
        return {'code': code, 't': f'{name}<{"x".join(map(str, shape + [el]))}>',
                'shape': shape, 'element': el, 'encoding': enc}
    if code == 18:
        return {'code': code, 't': f'tensor<*x{short(ref(ctx, r, "type", depth))}>'}
    if code == 15:
        return {'code': code, 't': 'tuple<' + ', '.join(
            short(ref(ctx, r, 'type', depth)) for _ in range(r.varint())) + '>'}
    if code == 9:
        return {'code': code, 't': f'complex<{short(ref(ctx, r, "type", depth))}>'}
    raise Bad(f'builtin type code {code} not handled by walker')


def builtin_attr(r, ctx, depth):
    code = r.varint()
    if code == 0:
        return {'code': code, 'a': '[' + ', '.join(
            str(short(ref(ctx, r, 'attr', depth))) for _ in range(r.varint())) + ']'}
    if code == 1:
        items = []
        for _ in range(r.varint()):
            k = short(ref(ctx, r, 'attr', depth))
            v = short(ref(ctx, r, 'attr', depth))
            items.append(f'{k} = {v}')
        return {'code': code, 'a': '{' + ', '.join(items) + '}'}
    if code in (2, 4):
        s = ctx['strings'][r.varint()]
        return {'code': code, 'a': ('@' if code == 4 else '') + repr(s)}
    if code == 3:
        s = ctx['strings'][r.varint()]
        return {'code': code, 'a': repr(s) + ' : ' + short(ref(ctx, r, 'type', depth))}
    if code == 5:
        s = '@' + ctx['strings'][r.varint()]
        for _ in range(r.varint()):
            s += '::@' + ctx['strings'][r.varint()]
        return {'code': code, 'a': s}
    if code == 6:
        return {'code': code, 'a': 'type ' + short(ref(ctx, r, 'type', depth))}
    if code == 7:
        return {'code': code, 'a': 'unit'}
    if code in (8, 9):
        t = ref(ctx, r, 'type', depth)
        tn = short(t)
        width = {'f16': 16, 'bf16': 16, 'f32': 32, 'f64': 64}.get(tn)
        if width is None:
            digits = ''.join(c for c in tn if c.isdigit())
            width = int(digits) if digits else 64
        if width <= 8:
            v = r.byte()
        elif width <= 64:
            v = r.svarint()
        else:
            v = [r.svarint() for _ in range(r.varint())]
        return {'code': code, 'a': f'{v} : {tn}'}
    if code == 11:
        fn = short(ref(ctx, r, 'attr', depth))
        return {'code': code, 'a': f'loc({fn}:{r.varint()}:{r.varint()})'}
    if code in (12, 13):
        locs = [short(ref(ctx, r, 'attr', depth)) for _ in range(r.varint())]
        md = short(ref(ctx, r, 'attr', depth)) if code == 13 else None
        return {'code': code, 'a': f'fused{locs}' + (f'<{md}>' if md else '')}
    if code == 14:
        n = short(ref(ctx, r, 'attr', depth))
        c = short(ref(ctx, r, 'attr', depth))
        return {'code': code, 'a': f'loc({n}({c}))'}
    if code == 10:
        a = short(ref(ctx, r, 'attr', depth))
        b = short(ref(ctx, r, 'attr', depth))
        return {'code': code, 'a': f'callsite({a} at {b})'}
    if code == 15:
        return {'code': code, 'a': 'loc(unknown)'}
    if code == 16:
        t = short(ref(ctx, r, 'type', depth))
        h = r.varint()
        dres = [x for x in ctx['resources'] if x['group'] == 'dialect']
        key = dres[h]['key'] if h < len(dres) else f'#{h}?'
        return {'code': code, 'a': f'dense_resource<{key}> : {t}', 'handle': h}
    if code in (17, 18):
        t = short(ref(ctx, r, 'type', depth))
        size = r.varint() if code == 17 else None
        blen = r.varint()
        boff = r.base + r.p
        blob = r.bytes(blen)
        return {'code': code, 'a': f'{"array" if code == 17 else "dense"}<{t}>',
                'count': size, 'blob_offset': boff, 'blob_len': blen,
                'blob_head': blob[:16].hex()}
    if code == 19:
        tref = ref(ctx, r, 'type', depth)
        splat = r.varint()
        count = 1
        if not splat:
            for dim in tref.get('shape', []):
                count *= dim
        values = [ctx['strings'][r.varint()] for _ in range(count)]
        return {'code': code, 'a': f'dense_string<{short(tref)}>',
                'splat': splat, 'values': values}
    if code == 22:
        fn = short(ref(ctx, r, 'attr', depth))
        locs = [r.varint() for _ in range(r.varint())]
        return {'code': code, 'a': f'loc({fn}:{locs})'}
    raise Bad(f'builtin attr code {code} not handled by walker')


def ir_walk(r, version, opnames, ctx, secs, depth=0):
    """Decode the region tree. Returns a list of op dicts."""
    out = []

    def block(rd, d):
        hdr = rd.varint()
        nops, has_args = hdr >> 1, hdr & 1
        args = []
        if has_args:
            for _ in range(rd.varint()):
                if version >= 4:
                    v = rd.varint()
                    t, has_loc = v >> 1, v & 1
                    loc = rd.varint() if has_loc else None
                else:
                    t, loc = rd.varint(), rd.varint()
                args.append({'type': short(decode_entry(ctx, 'type', t)), 'loc': loc})
            if version >= 3:
                if rd.byte():
                    raise Bad('use-list orders on block args not handled')
        ops = [op(rd, d) for _ in range(nops)]
        return {'num_ops': nops, 'args': args, 'ops': ops}

    def region(rd, d, isolated):
        start = rd.base + rd.p
        if version >= 2 and isolated:
            info, data = section(rd)
            if info['id'] != 4:
                raise Bad('isolated region not an IR section')
            sub = R(data, info['offset'])
            res = region_body(sub, d)
            res['lazy_section'] = info
            res['lazy_tiles'] = sub.left() == 0
            return res
        res = region_body(rd, d)
        res['offset'] = start
        return res

    def region_body(rd, d):
        nblocks = rd.varint()
        if nblocks == 0:
            return {'blocks': []}
        nvalues = rd.varint()
        return {'num_values': nvalues,
                'blocks': [block(rd, d) for _ in range(nblocks)]}

    def op(rd, d):
        start = rd.base + rd.p
        idx = rd.varint()
        name = opnames[idx]['name']
        mask = rd.byte()
        o = {'offset': start, 'name': name, 'mask': f'0x{mask:02x}'}
        o['loc'] = rd.varint()
        if mask & 0x01:
            o['attr_dict'] = rd.varint()
        if mask & 0x40:
            if version >= 5 and opnames[idx].get('registered'):
                o['prop_index'] = rd.varint()
            else:
                o['prop_attr'] = rd.varint()
        if mask & 0x02:
            o['result_types'] = [short(decode_entry(ctx, 'type', rd.varint()))
                                 for _ in range(rd.varint())]
        if mask & 0x04:
            o['operands'] = [rd.varint() for _ in range(rd.varint())]
        if mask & 0x08:
            o['successors'] = [rd.varint() for _ in range(rd.varint())]
        if mask & 0x20:
            raise Bad('use-list orders not handled')
        if mask & 0x10:
            v = rd.varint()
            n, iso = v >> 1, bool(v & 1)
            o['isolated'] = iso
            o['regions'] = [region(rd, d + 1, iso) for _ in range(n)]
        o['end'] = rd.base + rd.p
        return o

    top = block(r, 0)
    out.append(top)
    return out


def main():
    for path in sys.argv[1:]:
        try:
            rep = walk(path)
        except Bad as exc:
            rep = {'file': path, 'error': str(exc)}
        print(json.dumps(rep, indent=1, default=str))


if __name__ == '__main__':
    main()
