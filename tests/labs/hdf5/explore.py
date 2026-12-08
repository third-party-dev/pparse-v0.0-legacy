"""Throw-away HDF5 structure walker: prints every structure with offset and length, and file coverage."""
import struct, sys, zlib
data = open(sys.argv[1], 'rb').read(); N = len(data)
SIG = b"\x89HDF\r\n\x1a\n"
base = next(o for o in [0] + [512 << i for i in range(20)] if data[o:o+8] == SIG)
cov = []  # (start, end, name)
def mark(o, n, name): cov.append((o, o + n, name))
def u(o, n): return int.from_bytes(data[o:o+n], 'little')
UNDEF = (1 << 64) - 1
A = lambda a: a + base

def rot(x, k): return ((x << k) | (x >> (32 - k))) & 0xffffffff
def lookup3(key, init=0):
    M = 0xffffffff; n = len(key); a = b = c = (0xdeadbeef + n + init) & M; p = 0
    while n > 12:
        a = (a + int.from_bytes(key[p:p+4], 'little')) & M; b = (b + int.from_bytes(key[p+4:p+8], 'little')) & M; c = (c + int.from_bytes(key[p+8:p+12], 'little')) & M
        a = (a - c) & M; a ^= rot(c, 4); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 6); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 8); b = (b + a) & M
        a = (a - c) & M; a ^= rot(c, 16); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 19); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 4); b = (b + a) & M
        p += 12; n -= 12
    if n == 0: return c
    t = key[p:p+n] + bytes(12 - n)
    a = (a + int.from_bytes(t[0:4], 'little')) & M; b = (b + int.from_bytes(t[4:8], 'little')) & M; c = (c + int.from_bytes(t[8:12], 'little')) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c
CK = {'ok': 0, 'bad': 0}
def cksum(o, n, what):
    good = lookup3(data[o:o+n]) == u(o + n, 4); CK['ok' if good else 'bad'] += 1
    if not good: print(f"   !! checksum mismatch {what} @{o}")
def nbytes(v):
    n = 1
    while v >> (8 * n): n += 1
    return n
def bt2(addr):
    """All records of a v2 B-tree as (type, raw bytes)."""
    o = A(addr); assert data[o:o+4] == b'BTHD'
    typ, nodesize, recsize, depth = data[o+5], u(o+6, 4), u(o+10, 2), u(o+12, 2)
    root, nroot, total = u(o+16, 8), u(o+24, 2), u(o+26, 8)
    mark(o, 38, 'bt2 header'); cksum(o, 34, 'BTHD')
    maxn = [(nodesize - 10) // recsize]; cum = [maxn[0]]
    for i in range(1, depth + 1):
        ps = 8 + nbytes(maxn[i-1]) + (nbytes(cum[i-1]) if i > 1 else 0)
        maxn.append((nodesize - 10 - ps) // (recsize + ps)); cum.append((maxn[i] + 1) * cum[i-1] + maxn[i])
    out = []
    def node(a, n, lvl):
        p = A(a); assert data[p:p+4] == (b'BTIN' if lvl else b'BTLF'), (data[p:p+4], lvl)
        mark(p, nodesize, 'bt2 node'); q = p + 6
        recs = [data[q + i*recsize: q + (i+1)*recsize] for i in range(n)]; q += n * recsize
        if not lvl: out.extend(recs); cksum(p, q - p, 'BTLF'); return
        for i in range(n + 1):
            ca = u(q, 8); q += 8; w = nbytes(maxn[lvl-1]); cn = u(q, w); q += w
            if lvl > 1: q += nbytes(cum[lvl-1])
            node(ca, cn, lvl - 1)
            if i < n: out.append(recs[i])
        cksum(p, q - p, 'BTIN')
    if root != UNDEF: node(root, nroot, depth)
    assert len(out) == total, (len(out), total)
    return typ, out, f"bt2 type={typ} nodesize={nodesize} rec={recsize} depth={depth} total={total}"
def fheap(addr):
    o = A(addr); assert data[o:o+4] == b'FRHP'
    idlen, filtlen, flags, maxman = u(o+5, 2), u(o+7, 2), data[o+9], u(o+10, 4)
    p = o + 14; nexthuge, hugebt, freesp, fsaddr, mspace, malloc, iteroff, nman, hugesz, nhuge, tinysz, ntiny = (u(p + 8*i, 8) for i in range(12)); p += 96
    width, start, maxdirect, maxbits, startrows, root, currows = u(p, 2), u(p+2, 8), u(p+10, 8), u(p+18, 2), u(p+20, 2), u(p+22, 8), u(p+30, 2); p += 32
    if filtlen: p += 12 + filtlen
    mark(o, p + 4 - o, 'fheap header'); cksum(o, p - o, 'FRHP')
    offb = (maxbits + 7) // 8
    lenb = min((maxdirect.bit_length() - 1 + 7) // 8, (maxman.bit_length() - 1) // 8 + 1)
    hdr = 5 + 8 + offb + (4 if flags & 2 else 0)
    blocks = []  # (heap offset, size, file addr)
    if root != UNDEF:
        if currows == 0: blocks.append((0, start, root))
        else:
            ib = A(root); assert data[ib:ib+4] == b'FHIB'; q = ib + 5 + 8 + offb; off = 0
            maxdrows = (maxdirect.bit_length() - start.bit_length()) + 2
            for r in range(currows):
                size = start << max(0, r - 1)
                for k in range(width):
                    a = u(q, 8); q += 8
                    if r < maxdrows and filtlen: q += 12
                    if a != UNDEF and r < maxdrows: blocks.append((off, size, a))
                    elif a != UNDEF: print("   !! nested indirect block not followed")
                    off += size
            mark(ib, q + 4 - ib, 'fheap indirect'); cksum(ib, q - ib, 'FHIB')
    for off, size, a in blocks:
        b = A(a); assert data[b:b+4] == b'FHDB', data[b:b+4]; assert u(b + 13, offb) == off, (u(b+13, offb), off)
        mark(b, size, 'fheap direct')
        if flags & 2:
            blk = bytearray(data[b:b+size]); blk[hdr-4:hdr] = bytes(4); good = lookup3(bytes(blk)) == u(b + hdr - 4, 4); CK['ok' if good else 'bad'] += 1
            if not good: print(f"   !! FHDB checksum mismatch @{b}")
    def get(hid):
        t = (hid[0] >> 4) & 3
        if t == 2:
            n = (hid[0] & 15) + 1; return hid[1:1+n]
        assert t == 0, f"heap id type {t}"
        off = int.from_bytes(hid[1:1+offb], 'little'); ln = int.from_bytes(hid[1+offb:1+offb+lenb], 'little')
        for bo, size, a in blocks:
            if bo <= off < bo + size: return data[A(a) + off - bo: A(a) + off - bo + ln]
        raise ValueError(f"heap offset {off} not found")
    return get, f"fheap idlen={idlen} flags={flags} maxman={maxman} nman={nman} nhuge={nhuge} ntiny={ntiny} width={width} start={start} maxdirect={maxdirect} maxbits={maxbits} currows={currows} blocks={len(blocks)} filt={filtlen}"
def parse_link(b):
    f2 = b[1]; p = 2; lt = 0
    if f2 & 8: lt = b[p]; p += 1
    if f2 & 4: p += 8
    if f2 & 16: p += 1
    w = 1 << (f2 & 3); nl = int.from_bytes(b[p:p+w], 'little'); p += w; name = b[p:p+nl].decode(); p += nl
    return name, lt, (int.from_bytes(b[p:p+8], 'little') if lt == 0 else b[p:])
def chunk_index_v4(body, sz, filtered, shape, esize):
    f4, nd, enc = data[body+2], data[body+3], data[body+4]
    dims = [u(body+5+enc*i, enc) for i in range(nd)]; p = body + 5 + enc*nd; idx = data[p]; p += 1
    csize = 1
    for d in dims: csize *= d
    nchunks = 1
    for s_, c in zip(shape, dims): nchunks *= -(-s_ // c)
    out = []
    if idx == 1:
        fs = csize
        if f4 & 2: fs = u(p, 8); p += 12
        a = u(p, 8); out.append((a, fs))
        name = 'single'
    elif idx == 2:
        a = u(p, 8); out = [(a + i * csize, csize) for i in range(nchunks)] if a != UNDEF else []; name = 'implicit'
    elif idx == 3:
        pagebits = data[p]; a = u(p+1, 8); name = f'fixed array pagebits={pagebits}'
        if a != UNDEF:
            h = A(a); assert data[h:h+4] == b'FAHD'; client, esz, pb, nel, db = data[h+5], data[h+6], data[h+7], u(h+8, 8), u(h+16, 8)
            mark(h, 28, 'FAHD'); cksum(h, 24, 'FAHD'); name += f" client={client} entry={esz} n={nel}"
            d = A(db); assert data[d:d+4] == b'FADB'; q = d + 14
            assert nel <= (1 << pb), "paged fixed array not handled"
            for i in range(nel):
                ca = u(q, 8); out.append((ca, u(q+8, esz-12) if client else csize)); q += esz
            mark(d, q + 4 - d, 'FADB'); cksum(d, q - d, 'FADB')
    elif idx == 4:
        prm = list(data[p:p+5]); a = u(p+5, 8); name = f'ext array params(maxbits,idxelm,minptr,minelm,pagebits)={prm}'
        if a != UNDEF:
            h = A(a); assert data[h:h+4] == b'EAHD'; client, esz = data[h+5], data[h+6]
            stats = [u(h + 12 + 8*i, 8) for i in range(6)]; ib = u(h+60, 8); mark(h, 72, 'EAHD'); cksum(h, 68, 'EAHD')
            name += f" client={client} entry={esz} hdrparams={list(data[h+7:h+12])} stats={stats}"
            x = A(ib); assert data[x:x+4] == b'EAIB'; q = x + 14
            for i in range(data[h+8]):
                ca = u(q, 8)
                if ca != UNDEF: out.append((ca, u(q+8, esz-12) if client else csize))
                q += esz
            mark(x, q - x, 'EAIB (partial)')
            name += f" (index block elements only; rest={data[q:q+48].hex()})"
    elif idx == 5:
        a = u(p+6, 8); name = f'btree2 nodesize={u(p,4)}'
        if a != UNDEF:
            typ, recs, d = bt2(a); name += ' ' + d
            for r in recs: out.append((int.from_bytes(r[:8], 'little'), int.from_bytes(r[8:len(r)-4-8*(nd-1)], 'little') if typ == 11 else csize))
    else: name = f'index {idx}'
    for a, n in out:
        if a != UNDEF: mark(A(a), n, 'chunk')
    return f"v{data[body]} chunked flags={f4} dims={dims} nchunks={nchunks} index={name} chunks={out[:3]}{'...' if len(out) > 3 else ''} n={len(out)}"

MSG = {0:'nil',1:'dataspace',2:'linkinfo',3:'datatype',4:'fill_old',5:'fill',6:'link',7:'extfiles',8:'layout',9:'bogus',10:'groupinfo',11:'filter',12:'attribute',13:'comment',14:'mtime_old',15:'sohm',16:'continuation',17:'symtab',18:'mtime',19:'btreek',20:'drvinfo',21:'attrinfo',22:'refcount',23:'fsinfo'}
ver = data[base+8]
print(f"size={N} base={base} superblock v{ver}")
if ver in (0, 1):
    so, sl = data[base+13], data[base+14]; leafk, intk = u(base+16, 2), u(base+18, 2)
    p = base + 24 + (4 if ver == 1 else 0)
    baddr, fsaddr, eof, drv = (u(p + 8*i, 8) for i in range(4)); p += 32
    link, root, cache = u(p, 8), u(p+8, 8), u(p+16, 4)
    print(f" so={so} sl={sl} leafk={leafk} intk={intk} base_addr={baddr} eof={eof} root_oh={root} cache={cache} scratch={data[p+24:p+40].hex()}")
    mark(base, p + 40 - base, 'superblock')
else:
    so, sl, flags = data[base+9], data[base+10], data[base+11]
    baddr, ext, eof, root = (u(base + 12 + 8*i, 8) for i in range(4))
    print(f" so={so} sl={sl} flags={flags} base_addr={baddr} ext={ext} eof={eof} root_oh={root} csum={u(base+44,4):08x}")
    mark(base, 48, 'superblock'); cksum(base, 44, 'superblock')
    if ext != UNDEF: pending_ext = ext


A = lambda a: a + base   # addresses are relative to the base address (== superblock offset here)
seen = set()
def messages_v1(addr):
    o = A(addr); v, _, nmsg, refc, hsize = struct.unpack_from('<BBHII', data, o)
    assert v == 1, v
    mark(o, 16, 'oh1 prefix'); out = []
    blocks = [(o + 16, hsize)]
    while blocks:
        p, n = blocks.pop(0); mark(p, n, 'oh1 block'); end = p + n
        while p + 8 <= end and len(out) < nmsg:
            t, sz, fl = struct.unpack_from('<HHB', data, p)
            body = p + 8; out.append((t, fl, body, sz))
            if t == 16: blocks.append((A(u(body, 8)), u(body + 8, 8)))
            p = body + sz
    return out, f"v1 nmsg={nmsg} ref={refc} hsize={hsize}"
def messages_v2(addr):
    o = A(addr); assert data[o:o+4] == b'OHDR', data[o:o+4]
    fl = data[o+5]; p = o + 6
    if fl & 0x20: p += 16
    if fl & 0x10: p += 4
    w = 1 << (fl & 3); c0 = u(p, w); p += w
    out = []; blocks = [(p, c0, o)]; first = True
    while blocks:
        p, n, start = blocks.pop(0); end = p + n
        mark(start, end + 4 - start, 'oh2 chunk'); cksum(start, end - start, 'OHDR/OCHK')
        while p + 4 + (2 if fl & 4 else 0) <= end:
            t, sz, mf = struct.unpack_from('<BHB', data, p); body = p + 4 + (2 if fl & 4 else 0)
            out.append((t, mf, body, sz))
            if t == 16:
                ca, cl = A(u(body, 8)), u(body + 8, 8); assert data[ca:ca+4] == b'OCHK'
                blocks.append((ca + 4, cl - 8, ca))
            p = body + sz
    return out, f"v2 flags={fl:#x} chunk0={c0}"
def datatype(o):
    cv = data[o]; cls, v = cv & 15, cv >> 4; bits = u(o+1, 3); size = u(o+4, 4)
    names = ['fixed','float','time','string','bitfield','opaque','compound','reference','enum','vlen','array']
    return f"{names[cls]}(v{v},bits={bits:#x},size={size})"
def heap_name(heap_addr, off):
    h = A(heap_addr); assert data[h:h+4] == b'HEAP'
    dsize, free, daddr = u(h+8, 8), u(h+16, 8), A(u(h+24, 8))
    if heap_addr not in seen: seen.add(heap_addr); mark(h, 32, 'local heap hdr'); mark(daddr, dsize, 'local heap data')
    e = data.index(b'\0', daddr + off); return data[daddr+off:e].decode()
def btree_v1(addr, heap, out, depth=0):
    o = A(addr); assert data[o:o+4] == b'TREE', (addr, data[o:o+4])
    ntype, level, used = data[o+4], data[o+5], u(o+6, 2)
    if ntype == 0:
        mark(o, 24 + (2 * intk_ + 1) * 8 + 2 * intk_ * 8, f'btree1 group L{level}')
        p = o + 24
        for i in range(used):
            child = u(p + 8 + 16 * i, 8)
            if level: btree_v1(child, heap, out, depth + 1)
            else:
                s = A(child); assert data[s:s+4] == b'SNOD'; n = u(s+6, 2)
                mark(s, 8 + 2 * leafk_ * 40, 'SNOD')
                for j in range(n):
                    e = s + 8 + 40 * j
                    out.append((heap_name(heap, u(e, 8)), u(e+8, 8), u(e+16, 4), data[e+24:e+40]))
    return ntype, level, used
def chunk_btree(addr, ndims, out):
    o = A(addr); assert data[o:o+4] == b'TREE'
    ntype, level, used = data[o+4], data[o+5], u(o+6, 2); assert ntype == 1
    ksz = 8 + 8 * (ndims)
    mark(o, 24 + (2 * 32 + 1) * ksz + 2 * 32 * 8, f'btree1 chunk L{level} (assumed K=32)')
    p = o + 24
    for i in range(used):
        csize, mask = u(p, 4), u(p+4, 4); offs = [u(p + 8 + 8*k, 8) for k in range(ndims)]
        child = u(p + ksz, 8)
        if level: chunk_btree(child, ndims, out)
        else: out.append((offs, child, csize, mask)); mark(A(child), csize, 'chunk')
        p += ksz + 8
def gcol(addr):
    o = A(addr)
    if data[o:o+4] != b'GCOL': return 'BAD GCOL'
    if addr not in seen: seen.add(addr); mark(o, u(o+8, 8), 'global heap collection')
    return f"GCOL size={u(o+8,8)}"
def walk(addr, path):
    if addr in seen: print(f"{path}: (already seen @{addr})"); return
    seen.add(addr)
    o = A(addr)
    msgs, desc = messages_v2(addr) if data[o:o+4] == b'OHDR' else messages_v1(addr)
    print(f"{path} @{addr}: {desc}")
    children = []; ndims = None; dims_seen = []
    for t, fl, body, sz in msgs:
        info = ''
        if t == 1:
            v, nd, f2 = data[body], data[body+1], data[body+2]
            hdr = 8 if v == 1 else 4
            dims = [u(body + hdr + 8*i, 8) for i in range(nd)]; ndims = nd; dims_seen = dims
            info = f"v{v} dims={dims} flags={f2}" + (f" type={data[body+3]}" if v == 2 else '')
        elif t == 3: info = datatype(body)
        elif t == 17:
            bt, hp = u(body, 8), u(body+8, 8); ents = []; global intk_, leafk_
            info = f"btree={bt} heap={hp} " + str(btree_v1(bt, hp, ents))
            children += [(n, a) for n, a, c, s in ents if c != 2]
            info += ' ' + str([(n, a, c) for n, a, c, s in ents])
        elif t == 8:
            v = data[body]
            if v == 3:
                cls = data[body+1]
                if cls == 1:
                    a, s = u(body+2, 8), u(body+10, 8); info = f"v3 contiguous addr={a} size={s}"
                    if a != UNDEF: mark(A(a), s, 'contiguous data')
                elif cls == 0: info = f"v3 compact size={u(body+2,2)}"
                else:
                    nd = data[body+2]; a = u(body+3, 8); dims = [u(body+11+4*i, 4) for i in range(nd)]
                    ch = []
                    if a != UNDEF: chunk_btree(a, nd, ch)
                    info = f"v3 chunked nd={nd} btree={a} dims={dims} chunks={ch[:3]}{'...' if len(ch)>3 else ''} n={len(ch)}"
            elif v in (4, 5):
                cls = data[body+1]
                if cls == 1:
                    a, s = u(body+2, 8), u(body+10, 8); info = f"v4 contiguous addr={a} size={s}"
                    if a != UNDEF: mark(A(a), s, 'contiguous data')
                elif cls == 0: info = f"v4 compact size={u(body+2,2)}"
                elif cls == 2: info = chunk_index_v4(body, sz, None, dims_seen, 0)
                else: info = f"v4 class {cls}"
            else: info = f"layout v{v} {data[body:body+sz].hex()}"
        elif t == 11:
            v, nf = data[body], data[body+1]; p = body + (8 if v == 1 else 2); fs = []
            for _ in range(nf):
                fid = u(p, 2)
                if v == 1 or fid >= 256: nl = u(p+2, 2); p += 2
                else: nl = 0
                ffl, ncd = u(p+2, 2), u(p+4, 2); p += 6
                nm = data[p:p+nl]; p += (nl + 7) // 8 * 8 if v == 1 else nl
                cd = [u(p + 4*i, 4) for i in range(ncd)]; p += 4 * ncd + (4 if v == 1 and ncd % 2 else 0)
                fs.append((fid, nm.rstrip(b'\0').decode(), ffl, cd))
            info = f"v{v} {fs}"
        elif t == 12:
            v = data[body]
            if v == 1:
                nl, dl, sl_ = u(body+2, 2), u(body+4, 2), u(body+6, 2); p = body + 8
                name = data[p:p+nl].rstrip(b'\0').decode(); p += (nl+7)//8*8; dt = p; p += (dl+7)//8*8; sp = p; p += (sl_+7)//8*8
            else:
                nl, dl, sl_ = u(body+2, 2), u(body+4, 2), u(body+6, 2); p = body + 8 + (1 if v == 3 else 0)
                name = data[p:p+nl].rstrip(b'\0').decode(); p += nl; dt = p; p += dl; sp = p; p += sl_
            raw = data[p:body+sz]
            info = f"v{v} {name!r} dt={datatype(dt)} dtlen={dl} splen={sl_} data[{len(raw)}]={raw[:24].hex()}"
            if data[dt] & 15 == 9 and len(raw) >= 16: info += ' -> ' + gcol(u(p+4, 8)) + f" idx={u(p+12,4)}"
        elif t == 2:
            v, f2 = data[body], data[body+1]; p = body + 2 + (8 if f2 & 1 else 0)
            fh, bt = u(p, 8), u(p+8, 8); info = f"v{v} flags={f2} fheap={fh} bt2name={bt}" + (f" bt2order={u(p+16,8)}" if f2 & 2 else '')
            if fh != UNDEF:
                get, d1 = fheap(fh); typ, recs, d2 = bt2(bt); info += f" {d1}; {d2}"
                for r in recs:
                    name, lt, val = parse_link(get(r[4:]))
                    assert lookup3(name.encode()) == int.from_bytes(r[:4], 'little'), 'name hash'
                    if lt == 0: children.append((name, val))
                    info += f"\n      dense link {name!r} type={lt} -> {val}"
        elif t == 21:
            v, f2 = data[body], data[body+1]; p = body + 2 + (2 if f2 & 1 else 0)
            fh, bt = u(p, 8), u(p+8, 8); info = f"v{v} flags={f2} fheap={fh} bt2name={bt}"
            if fh != UNDEF:
                get, d1 = fheap(fh); typ, recs, d2 = bt2(bt); info += f" {d1}; {d2}"
                for r in recs[:4]:
                    b = get(r[:8]); nl = int.from_bytes(b[2:4], 'little'); info += f"\n      dense attr {b[9:9+nl]!r} v{b[0]} msgflags={r[8]} order={int.from_bytes(r[9:13],'little')}"
        elif t == 6:
            v, f2 = data[body], data[body+1]; p = body + 2; lt = 0
            if f2 & 8: lt = data[p]; p += 1
            if f2 & 4: p += 8
            if f2 & 16: p += 1
            w = 1 << (f2 & 3); nl = u(p, w); p += w; name = data[p:p+nl].decode(); p += nl
            if lt == 0: a = u(p, 8); children.append((name, a)); info = f"v{v} flags={f2:#x} hard {name!r} -> {a}"
            else: info = f"v{v} flags={f2:#x} type={lt} {name!r} value={data[p:body+sz]!r}"
        elif t == 16: info = f"addr={u(body,8)} len={u(body+8,8)}"
        elif t == 5: info = f"v{data[body]} {data[body:body+sz].hex()}"
        elif t == 0: info = f"({sz} bytes)"
        else: info = data[body:body+min(sz, 40)].hex()
        print(f"   msg {MSG.get(t, t)}({t}) fl={fl:#x} @{body} len={sz}: {info}")
    for n, a in children: walk(a, path.rstrip('/') + '/' + n)
intk_, leafk_ = (intk, leafk) if ver in (0, 1) else (16, 4)
try: walk(root, '/')
except Exception as e:
    import traceback; traceback.print_exc()
# signatures present in the file
import re
sigs = {}
for m in re.finditer(rb'TREE|HEAP|SNOD|GCOL|OHDR|OCHK|FRHP|FHDB|FHIB|BTHD|BTIN|BTLF|FSHD|FSSE|SMTB|SMLI|FADB|FAHD|EAHD|EAIB|EADB|EASB', data): sigs.setdefault(m.group().decode(), []).append(m.start())
print("signatures:", {k: (len(v), v[:6]) for k, v in sigs.items()})
cov.sort(); covered = 0; last = 0; gaps = []
for s, e, n in cov:
    if s > last: gaps.append((last, s))
    covered += max(0, e - max(s, last)); last = max(last, e)
if last < N: gaps.append((last, N))
print("checksums", CK)
print(f"coverage {covered}/{N} = {100*covered/N:.1f}%  gaps:", [(a, b - a, 'zero' if not any(data[a:b]) else 'data') for a, b in gaps][:40])
