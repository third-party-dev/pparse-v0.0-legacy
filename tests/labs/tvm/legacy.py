import tvm, numpy as np
from tvm import relay
from pathlib import Path
print(tvm.__version__)
x=relay.var('x',shape=(2,3))
w=relay.var('w',shape=(2,3))
with tvm.transform.PassContext(opt_level=1):
    e=relay.build(tvm.IRModule.from_expr(relay.Function([x,w],x+w)),target='llvm',params={'w':np.arange(6,dtype='float32').reshape(2,3)})
Path('legacy.json').write_text(e.get_graph_json())
Path('legacy.params').write_bytes(tvm.runtime.save_param_dict(e.get_params()))
e.export_library('legacy.so')
