No oracle: JOYY publishes neither a converter nor the engine's source. The parser is checked against redundancy in 15 public files
(docs/formats/FORMAT-vnnmodel.md, "Inferences"). To repeat that, put `models/*/*.vnnmodel` of https://gitee.com/flyaha/VNN (MIT) in
one directory and run

    PPARSE_VNN_SAMPLES=<directory> python3 -m pytest tests/unit/test_vnnmodel_parser.py
