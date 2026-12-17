# ML.NET byte oracle

Keep the public snapshots in a scratch directory outside the repository.
The samples originate in the Microsoft ML.NET sample repository.

| Local name | Public sample |
| --- | --- |
| `Iris.zip` | [IrisClassificationModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/MulticlassClassification_Iris/IrisClassification/MLModels/IrisClassificationModel.zip) |
| `SDCA.zip` | [SDCAModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/SDCAModel.zip) |
| `FastTreeModel.zip` | [FastTreeModel.zip](https://github.com/dotnet/machinelearning-samples/blob/master/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/FastTreeModel.zip) |

From the pparse package directory run the oracle and the format test.
The independent oracle requires only Python's standard library.

```sh
python -I tests/labs/mlnet/oracle.py "$MLNET_LAB_DIR"
PPARSE_MLNET_ORACLE="$MLNET_LAB_DIR" python -m pytest tests/unit/test_mlnet_parser.py
```

The oracle verifies Model.key limits and writes loader identifiers and
array hashes to `mlnet.oracle.json`. Verification uses the layout in
[Microsoft ML.NET e33e0ef](https://github.com/dotnet/machinelearning/tree/e33e0efa061695b15a7380a964040ed74efebb4d).
