import os
os.environ["FLAGS_enable_pir_api"] = "0"
import paddle
paddle.enable_static()
x = paddle.static.data("x", [None, 4], "float32")
y = paddle.static.nn.fc(paddle.static.nn.fc(x, 3, activation="relu"), 2)
exe = paddle.static.Executor(paddle.CPUPlace()); exe.run(paddle.static.default_startup_program())
paddle.static.save_inference_model("/out/legacy/tiny", [x], [y], exe)
for r, d, fs in os.walk("/out/legacy"):
    for f in fs: print(os.path.join(r, f), os.path.getsize(os.path.join(r, f)))
