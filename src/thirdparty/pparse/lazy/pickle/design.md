This pickle parser is multi phased.
- In the first phase, we parse out each of the OpCodes.
- Once we have a listing of OpCode objects to work with, we go through the list and attempt to construct a higher level node tree that more closely represents the python object the pickle data represents.

Both of these phases are manged by a single 'Parser' class.

A view object can then be used to reference the node tree in a more pythonic manner.

Note: No external code will be executed in the parsing of the pickle. All external code execution is deferred.


## joblib inline arrays (TASK-101)

With the `joblib` option (default on), a `BUILD` on a `joblib.numpy_pickle.NumpyArrayWrapper`
call node (recognised by its module and class name only) switches to `JoblibArrayPad` /
`JoblibArrayData`, which skip the pad byte, the 0xFF fill and the raw array bytes and put a
`JoblibArrayNode` in place of the wrapper on the VM stack. Those bytes are data that is never
read while parsing, never opcodes, and nothing is executed. Object arrays are a nested pickle
stream: the VM state is saved in `NodeVmContext.nested` and restored at the nested `STOP`.
Layout and evidence: docs/formats/FORMAT-joblib.md.
