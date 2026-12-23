# tosa lab

- `generate.sh` rebuilds the committed `.tosa` files from their JSON with flatc (1.x schema for the serialization
  library examples, 0.80 schema for `fc_v0.80`).
- Public samples (Netron's test list; licence unknown, not committed). Download into an empty DIR and run
  `TOSA_SAMPLE_DIR=DIR python3 -m pytest tests/unit/test_tosa_parser.py -k public`:

| URL | file | sha256 |
| --- | --- | --- |
| https://github.com/user-attachments/files/25430429/conv_net_v0.80.tosa.zip | conv_net_v0.80.tosa | 1a29f0ccefc52195f8ca95f10083d80e307b6f8919d29dd4cd64996f7b0e51d0 |
| https://github.com/user-attachments/files/25430431/conv_net_v1.0.tosa.zip | conv_net_v1.0.tosa | c6fefe4eb13a18367ff797adfe627e790151fc59b55dc961ed8ba7a463355428 |
| https://github.com/user-attachments/files/25799955/conv_net_v1.0.json.zip | conv_net_v1.0.json | ed0495a81cda7dc2c69d402138f0e688d025b5be26db216a6bac96d6878f7453 |
| https://github.com/user-attachments/files/25430433/squeezenet_v1.1.tosa.zip | squeezenet_v1.1.tosa | 4ee1e135b11b0596a72e7e78ecadb187606732c06742b9355087cb5b04a956a2 |
