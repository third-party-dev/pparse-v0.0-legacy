"""Make small MPEG NNC streams with NNCodec and dump its own decode as the oracle."""
import sys,types,json,hashlib
fw=types.ModuleType("framework"); fw.__path__=[]
for n,a in (("tensorflow_model","is_tef_model"),("pytorch_model","is_pyt_model")):
    m=types.ModuleType("framework."+n); setattr(m,a,lambda x:False); setattr(fw,n,m); sys.modules["framework."+n]=m
sys.modules["framework"]=fw
import numpy as np, nnc
r=np.random.RandomState(0); f=lambda *s:(r.randn(*s)*0.1).astype(np.float32)
small={"a.weight":f(4,3),"a.bias":f(4)}
mixed={"conv.weight":f(8,3,3,3),"conv.bias":f(8),"fc.weight":f(40,64),"steps":np.array([7],np.int32)}
big={"fc.weight":f(300,400)}
blk={"c.weight":f(16,8,3,3),"c.bias":f(16),"bn.weight":f(16),"bn.bias":f(16),"bn.running_mean":f(16),"bn.running_var":np.abs(f(16))}
bt={"block_identifier":{k:"0" for k in blk},"parameter_type":dict(zip(blk,["weight","bias","bn.gamma","bn.beta","bn.mean","bn.var"]))}
cases={"small":(small,{}),"small_nodq":(small,dict(use_dq=False)),"mixed":(mixed,{}),"mixed_codebook":(mixed,dict(codebook_mode=1)),"mixed_scan1":(mixed,dict(scan_order=1)),"big":(big,dict(qp=-60)),"big_scan1":(big,dict(qp=-60,scan_order=1)),"block":(blk,dict(block_id_and_param_type=bt,bnf=True))}
# Without bnf the four batch norm vectors stay in the BLOCK unit; the offsets keep them apart.
r=np.random.RandomState(1)
bn={"c.weight":f(16,8,3,3),"c.bias":f(16),"bn.weight":f(16)+1,"bn.bias":f(16)+2,"bn.running_mean":f(16)+3,"bn.running_var":np.abs(f(16))+4}
cases["block_bn"]=(bn,dict(block_id_and_param_type={k:dict(v) for k,v in bt.items()},bnf=False))
for n,(p,kw) in cases.items():
    try:
        nnc.compress({k:v.copy() for k,v in p.items()},bitstream_path=f"/out/{n}.nnc",verbose=False,**kw)
        d=nnc.decompress(f"/out/{n}.nnc",verbose=False)
        json.dump({k:dict(dtype=str(v.dtype),shape=list(v.shape),sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in d.items()},open(f"/out/{n}.oracle.json","w"),indent=1); print("ok",n)
    except BaseException as e:
        import traceback; print("FAIL",n,repr(e)[:300]); traceback.print_exc(limit=-2)
