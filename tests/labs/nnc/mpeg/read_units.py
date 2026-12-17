import sys,json,os
class B:
    def __init__(s,d): s.d=d;s.p=0
    def u(s,n):
        v=0
        for _ in range(n): v=v*2+((s.d[s.p>>3]>>(7-(s.p&7)))&1); s.p+=1
        return v
    def ue(s,k):
        x=0
        while not s.u(1): x+=1<<k; k+=1
        return x+(s.u(k) if k else 0)
    def ie(s,k): x=s.ue(k); return (x+1)>>1 if x&1 else -(x>>1)
    def i(s,n): v=s.u(n); return v-(1<<n) if v>>(n-1) else v
    def align(s):   # byte_alignment(): one '1' bit then zeros to the boundary
        assert s.u(1)==1; z=-s.p%8; assert s.u(z)==0 if z else True
    def st(s): assert s.p%8==0; a=s.p//8; e=s.d.index(0,a); s.p=(e+1)*8; return s.d[a:e].decode()
def cb(b):
    egk=b.u(4); n=b.ue(2); z=(n>>1)+b.ie(2); b.ie(7)
    for _ in range(z): b.ue(egk)
    for _ in range(n-z-1): b.ue(egk)
    return dict(egk=egk,size=n,zero=z)
def unit(d,mps):
    b=B(d); f=b.u(1); size=b.u(31 if f else 15); r=dict(size=size,flag=f,type=b.u(6),indep=b.u(1)); 
    if b.u(1): r['pdc']=b.u(8)
    t=r['type']
    if t==0: r['profile']=b.u(8)
    elif t==1:
        r['flags']=[b.u(1) for _ in range(5)]; r['qm']=b.u(3); r['idxref']=b.u(1); assert b.u(7)==0
        if r['qm']: r['qp_density']=b.u(3); r['qp']=b.i(13)
        b.align()
    elif t==3: r['storage']=b.u(8); r['compr']=b.u(8); r['data_len']=size-b.p//8; b.p=size*8
    elif t==5:
        pt=r['pt']=b.u(5); multi=b.u(1); fmt=b.u(1); inp=b.u(1)
        if multi: n=b.ue(7)+2; b.align(); r['ids']=[b.st() for _ in range(n)]
        else: r['ids']=[b.st()]
        c=0
        if pt in(1,3):
            c=b.u(1)
            if c: r['cb']=cb(b)
        dq=0
        if pt!=2: dq=r['dq']=b.u(1)
        if fmt: r['fmt']=b.u(7)
        cpt=0;dims=None
        if inp:
            td=b.u(1);cu=b.u(1);cpt=r['cpt']=b.u(4)
            if cpt&1: r['rank']=b.ue(3); r['g_rows']=b.ue(3)
            if td: dims=r['dims']=[b.ue(7) for _ in range(b.ue(1))]
            assert not(multi and pt!=3)
            if cu: r['unary']=b.u(8)
        assert not cpt&1
        if len(dims)>1:
            so=r['scan']=b.u(4)
            if so:
                n=((dims[0]+(4<<so)-1)>>(2+so))-1; off=0;eps=[]
                for j in range(n):
                    b.u(8); dq and b.u(3); off=b.ue(11) if j==0 else off+b.ie(7); eps.append(off)
                r['eps']=eps
        b.align(); r['hdr']=b.p//8; r['payload']=size-r['hdr']
    if t!=5: assert b.p==size*8,(b.p,size)
    return r
for fn in sys.argv[1:]:
    d=open(fn,'rb').read(); o=0; U=[]
    while o<len(d):
        u=unit(d[o:],None); assert 0<u['size']<=len(d)-o; u['at']=o; o+=u['size']; U.append(u)
    assert o==len(d); print('==',os.path.basename(fn),len(d),'tiles; types',[u['type'] for u in U])
    for u in U: print('  ',{k:(v if k!='eps' else (len(v),v[-3:])) for k,v in u.items()})
    O=json.load(open(fn[:-4]+'.oracle.json'))
    if not any(len(u.get('ids',[]))>1 for u in U): print('   oracle match:',{u['ids'][0]:u['dims'] for u in U if 'ids' in u}=={k:v['shape'] for k,v in O.items()})
    else: print('   oracle:',{k:v['shape'] for k,v in O.items()})
