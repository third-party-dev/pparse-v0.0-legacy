Oracle for the TNN parser: `repack.cc` loads a model with TNN's `ModelInterpreter` and writes it with its `ModelPacker`.

    curl -L https://codeload.github.com/Tencent/TNN/tar.gz/refs/heads/master | tar xz
    cmake -S TNN-master -B build -DTNN_SYMBOL_HIDE=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_CXX_FLAGS="-O0 -w -include cstdint"
    make -C build -j8 TNN
    g++ -include cstdint -ITNN-master/source -ITNN-master/include repack.cc -o repack -Lbuild -lTNN -Wl,-rpath,$PWD/build
    ./repack in.tnnproto in.tnnmodel out.tnnproto out.tnnmodel

The public pair is `model/SqueezeNet/squeezenet_v1.1.tnn{proto,model}` in the same archive; set `PPARSE_TNN_SAMPLE` to its
`.tnnmodel` to run the test over it.
