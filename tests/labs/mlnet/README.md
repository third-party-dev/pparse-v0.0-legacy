# ML.NET byte oracle

Keep the public snapshots in a scratch directory outside the repository.
The samples originate in the Microsoft ML.NET sample repository.

| Local name | Public sample |
| --- | --- |
| `Iris.zip` | [IrisClassificationModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/MulticlassClassification_Iris/IrisClassification/MLModels/IrisClassificationModel.zip) |
| `SDCA.zip` | [SDCAModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/SDCAModel.zip) |
| `FastTreeModel.zip` | [FastTreeModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/FastTreeModel.zip) |
| `datatypes.idv` (optional) | [ML.NET e33e0ef test/data/datatypes.idv](https://github.com/dotnet/machinelearning/blob/e33e0efa061695b15a7380a964040ed74efebb4d/test/data/datatypes.idv), 809 B, SHA-256 `a2563d3fbf35ef732bb935b2841762b828ca808806d2354f8361547b7b2e4106` |
| `termlookup.zip` (optional) | [ML.NET e33e0ef test/data/backcompat/termlookup.zip](https://github.com/dotnet/machinelearning/blob/e33e0efa061695b15a7380a964040ed74efebb4d/test/data/backcompat/termlookup.zip), 38,180 B |
| `keep-model.zip`, `ap_with_norm.zip`, `ngram.zip` (optional) | ML.NET e33e0ef `test/data/backcompat/` |
| `FastTreeTweedieModel.zip` (optional) | [samples …/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/FastTreeTweedieModel.zip](https://github.com/dotnet/machinelearning-samples/blob/main/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/FastTreeTweedieModel.zip) |
| `TaxiFareModel.zip` (optional) | [samples …/Regression_TaxiFarePrediction/TaxiFarePrediction/MLModels/TaxiFareModel.zip](https://github.com/dotnet/machinelearning-samples/blob/main/samples/csharp/getting-started/Regression_TaxiFarePrediction/TaxiFarePrediction/MLModels/TaxiFareModel.zip) (11,836 B) |
| `TinyYoloModel.zip` (optional, 59 MB, Git LFS) | [samples …/ObjectDetection-Onnx/OnnxObjectDetectionWeb/ML/MLNETModel/TinyYoloModel.zip](https://github.com/dotnet/machinelearning-samples/blob/main/samples/csharp/end-to-end-apps/ObjectDetection-Onnx/OnnxObjectDetectionWeb/ML/MLNETModel/TinyYoloModel.zip) |

From the pparse package directory run the oracle and the format test.
The independent oracle requires only Python's standard library.

```sh
python -I tests/labs/mlnet/oracle.py "$MLNET_LAB_DIR"
PPARSE_MLNET_ORACLE="$MLNET_LAB_DIR" python -m pytest tests/unit/test_mlnet_parser.py
```

The oracle verifies Model.key limits and writes loader identifiers and
array hashes to `mlnet.oracle.json`. Verification uses the layout in
[Microsoft ML.NET e33e0ef](https://github.com/dotnet/machinelearning/tree/e33e0efa061695b15a7380a964040ed74efebb4d).
