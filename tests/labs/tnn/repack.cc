// Load a TNN model with TNN's own reader and write it again with its packer:  repack in.tnnproto in.tnnmodel out.tnnproto out.tnnmodel
#include <fstream>
#include <iostream>
#include <sstream>

#include "tnn/interpreter/tnn/model_interpreter.h"
#include "tnn/interpreter/tnn/model_packer.h"

static std::string slurp(const char *path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    std::vector<std::string> params = {slurp(argv[1]), slurp(argv[2])};
    TNN_NS::ModelInterpreter interpreter;
    auto status = interpreter.Interpret(params);
    if (status != TNN_NS::TNN_OK) {
        std::cerr << "load: " << status.description() << "\n";
        return 1;
    }
    TNN_NS::ModelPacker packer(interpreter.GetNetStructure(), interpreter.GetNetResource());
    status = packer.Pack(argv[3], argv[4]);
    std::cerr << "layers " << interpreter.GetNetStructure()->layers.size() << " resources " << interpreter.GetNetResource()->resource_map.size()
              << " constants " << interpreter.GetNetResource()->constant_map.size() << " pack: " << status.description() << "\n";
    return status == TNN_NS::TNN_OK ? 0 : 1;
}
