"""Small profile 1 streams from nncodec2 (ISO/IEC 15938-17 edition 2) and its own decode as the oracle."""
import sys,types,json,hashlib
import numpy as np
import nncodec
fw=types.ModuleType("nncodec.framework"); fw.__path__=[]
for n,a in (("tensorflow_model","is_tef_model"),("pytorch_model","is_pyt_model")):
    m=types.ModuleType("nncodec.framework."+n); setattr(m,a,lambda x:False); setattr(fw,n,m); sys.modules["nncodec.framework."+n]=m
u=types.ModuleType("nncodec.framework.use_case_init"); fw.use_case_init=u; sys.modules["nncodec.framework.use_case_init"]=u
sys.modules["nncodec.framework"]=fw; nncodec.framework=fw
from nncodec.nnc import compression as c
r=np.random.RandomState(0); f=lambda *s:(r.randn(*s)*0.1).astype(np.float32)
small={"a.weight":f(4,3),"a.bias":f(4)}
mixed={"conv.weight":f(8,3,3,3),"conv.bias":f(8),"fc.weight":f(40,64),"steps":np.array([7],np.int32)}
sparse={"s.weight":f(24,32),"z.weight":np.zeros((6,5),np.float32),"p.weight":np.abs(f(12,20))}
sparse["s.weight"][::3]=0
sparse["p.weight"][sparse["p.weight"]<0.12]=0
blk={"c.weight":f(16,8,3,3),"c.bias":f(16),"bn.weight":f(16)+1,"bn.bias":f(16)+2,"bn.running_mean":f(16)+3,"bn.running_var":np.abs(f(16))+4}
bt={"block_identifier":{k:"0" for k in blk},"parameter_type":dict(zip(blk,["weight","bias","bn.gamma","bn.beta","bn.mean","bn.var"]))}
cases={"small":(small,{}),"small_nodq":(small,dict(use_dq=False)),"mixed":(mixed,{}),"codebook":(mixed,dict(codebook_mode=1)),
 "codebook2":(sparse,dict(codebook_mode=2,use_dq=False)),"sparse_cb":(sparse,dict(codebook_mode=1,qp=-10)),"rowskip":(sparse,dict(row_skipping=True)),
 "rowskip_scan1":(sparse,dict(row_skipping=True,scan_order=1)),"scan1":(mixed,dict(scan_order=1)),"block":(blk,dict(block_id_and_param_type=bt)),
 "presignal":(small,dict(pre_signalling=True)),"difference":(small,dict(compress_differences=True))}
for n,(p,kw) in cases.items():
    try:
        kw.setdefault("block_id_and_param_type",None)
        bs=c.compress({k:v.copy() for k,v in p.items()},bitstream_path=f"/out/{n}.nnc",verbose=False,**kw)
        d=c.decompress(f"/out/{n}.nnc",verbose=False)
        d=d[0] if isinstance(d,tuple) else d
        json.dump({k:dict(dtype=str(v.dtype),shape=list(v.shape),sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in d.items()},open(f"/out/{n}.oracle.json","w"),indent=1); print("ok",n)
    except BaseException as e:
        import traceback; print("FAIL",n,repr(e)[:300]); traceback.print_exc(limit=-3)
