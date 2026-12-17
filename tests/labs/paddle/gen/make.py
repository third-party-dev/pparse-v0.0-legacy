import paddle, numpy as np, os, json, sys
paddle.seed(1); np.random.seed(1)
O = "/out"
info = {"paddle": paddle.__version__, "numpy": np.__version__}

class Net(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.fc1 = paddle.nn.Linear(4, 3)
        self.bn = paddle.nn.BatchNorm1D(3)
        self.fc2 = paddle.nn.Linear(3, 2)
    def forward(self, x):
        return self.fc2(paddle.nn.functional.relu(self.bn(self.fc1(x))))

net = Net(); net.eval()
spec = [paddle.static.InputSpec([None, 4], "float32", "x")]
# 1. PIR (default in 3.x) jit.save -> .json + .pdiparams
paddle.jit.save(net, f"{O}/pir/tiny", input_spec=spec)
# 2. legacy ProgramDesc via the old IR flag
os.environ["FLAGS_enable_pir_api"] = "0"
# 3. state dicts, pickle protocols 2 and 4, plus bf16/int8 tensors
sd = net.state_dict()
paddle.save(sd, f"{O}/sd/tiny_p4.pdparams", protocol=4)
paddle.save(sd, f"{O}/sd/tiny_p2.pdparams", protocol=2)
try:
    paddle.save(sd, f"{O}/sd/tiny_default.pdparams")
except Exception as e:
    info["default_err"] = repr(e)
opt = paddle.optimizer.Adam(parameters=net.parameters())
paddle.save(opt.state_dict(), f"{O}/sd/tiny.pdopt")
# 4. binary-format single tensors with dtypes and a LoD-less stream
for dt in ["float32", "float16", "bfloat16", "int8", "int64", "bool", "uint8", "complex64"]:
    t = paddle.to_tensor(np.arange(6).reshape(2, 3)).astype(dt)
    try:
        paddle.save(t, f"{O}/bin/t_{dt}.bin", use_binary_format=True)
    except Exception as e:
        info["bin_" + dt] = repr(e)
json.dump(info, open(f"{O}/info.json", "w"), indent=1)
for r, d, fs in os.walk(O):
    for f in fs: print(os.path.join(r, f), os.path.getsize(os.path.join(r, f)))
