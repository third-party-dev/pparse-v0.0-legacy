# DL4J regression oracle

DL4J's own regression-test models carry real weights plus a saved input and output for each model. They come from
[KonduitAI/dl4j-test-resources](https://github.com/KonduitAI/dl4j-test-resources) (Apache-2.0), under
`src/main/resources/regression_testing/100b6/`. They are committed unmodified in `tests/data/dl4j` (LICENSE,
SOURCE.txt), so the test runs by default. `PPARSE_DL4J_REGRESSION` can point the test at another copy:

| File | Size | SHA-256 |
| --- | --- | --- |
| `CustomLayerExample_100b6_double.bin` | 2,440 | `38dd6f128de42ffa42ae5abcc814d7bd43d29e99ee6adf6b3d6a64d0ccc25c6c` |
| `CustomLayerExample_100b6_float.bin` | 1,918 | `019b4457e28b0fc2d884533c8ed1aea8561c345be7048a0508c31a4549490fdd` |
| `CustomLayerExample_100b6_half.bin` | 1,638 | `c15a6b634c443bd538f4512fd2aa3d2591a4eb67ecb963358a5b011b5f1635ed` |
| `SyntheticBidirectionalRNNGraph_100b6.bin` | 18,247 | `0ab0623410b61ab9dfa369014a81008d5ef6a44ce3d317095cae91547f42519a` |
| `SyntheticCNN_100b6.bin` | 6,589 | `3e22c011a30613d6eaf75f52e0491e68d233ba423a0de31328c2f564b101329e` |

Each model also needs its matching `<Model>_Input_100b6[_dtype].bin` and `<Model>_Output_100b6[_dtype].bin` from the same directory.

```sh
python -I tests/labs/dl4j/forward.py "$DL4J_REGRESSION_DIR"
PPARSE_DL4J_REGRESSION="$DL4J_REGRESSION_DIR" python -m pytest tests/unit/test_dl4j_parser.py
```

`forward.py` computes each network in numpy from pparse's parameter slices, following the DL4J 1.0.0-beta6 layer
code. It compares the result with the saved output. Expected maximum errors: double 5.6e-17, float 1.3e-8, half
1.1e-4, bidirectional LSTM/SimpleRnn graph 7.8e-8, CNN (conv, separable, depthwise) 5.6e-8. A wrong slice order
or storage order gives errors of 1e-2 to 1e-1.
