# Paddle

`framework.proto` is `paddle/fluid/framework/framework.proto` of Paddle 3.4.0 (9ec620dd, Apache-2.0) with one change, marked in the file: field 3 of
`ProgramDesc` and its messages are back from 1.8.5, so that programs of Paddle 1.x are read whole. `framework.fbs` is
`lite/model_parser/flatbuffers/framework.fbs` of Paddle-Lite (8c07d68f, Apache-2.0, see LICENSE), unchanged.
`packages/thirdparty_pparse/docs/formats/FORMAT-paddle.md` has the details.
