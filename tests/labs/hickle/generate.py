from pathlib import Path
import hashlib
import hickle
import h5py
import numpy as np
class Custom:
    def __init__(self):
        self.number = 42
out=Path(__import__('sys').argv[1])
array=np.arange(6,dtype='>f4').reshape(2,3)
hickle.dump({'w':array,'nested':[array,np.arange(4,dtype='<i2')], 'custom':Custom()}, out, compression='gzip')
def show(name, node):
    def attr(key,value):
        if isinstance(value,h5py.Reference):
            return node.file[value].name if value else None
        return value
    print(name, getattr(node,'shape',None), {k:attr(k,v) for k,v in node.attrs.items()})
with h5py.File(out) as f:
    show('/',f)
    f.visititems(show)
print(hickle.__version__, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())
