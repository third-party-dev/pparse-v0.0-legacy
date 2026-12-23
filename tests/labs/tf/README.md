Samples and expected values for the TensorFlow parser (`tests/data/tf`):

    python3 -m venv venv && venv/bin/pip install tensorflow-cpu
    venv/bin/python make_samples.py ../../data/tf

Public files read without errors: `saved_model_half_plus_two_cpu` of tensorflow/serving and, from tensorflow/tensorflow v2.22.0,
`tensorflow/lite/testdata/multi_add.pb`, `tensorflow/cc/saved_model/testdata/{half_plus_two,half_plus_two_v2,half_plus_two_pbtxt}/00000123`,
`.../{VarsAndArithmeticObjectGraph,CyclicModule,x_plus_y_v2_debuginfo}`, the two SavedModels in
`tensorflow/python/compiler/tensorrt/test/testdata` and `tensorflow/core/grappler/costs/graph_properties_testdata/function_functional_while.pbtxt`.
