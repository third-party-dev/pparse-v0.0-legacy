#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "leveldb/db.h"
#include "leveldb/dumpfile.h"
#include "leveldb/env.h"
#include "leveldb/filter_policy.h"

void Check(const leveldb::Status& status) {
  if (!status.ok()) {
    std::cerr << status.ToString() << '\n';
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::exists(argv[1])) {
    std::cerr << "Provide a new output directory\n";
    return 1;
  }
  const std::unique_ptr<const leveldb::FilterPolicy> filter(
      leveldb::NewBloomFilterPolicy(10));
  leveldb::Options options;
  options.create_if_missing = true;
  options.block_size = 1024;
  options.block_restart_interval = 2;
  options.compression = leveldb::kNoCompression;
  options.filter_policy = filter.get();

  leveldb::DB* result = nullptr;
  Check(leveldb::DB::Open(options, argv[1], &result));
  const std::unique_ptr<leveldb::DB> db(result);
  std::vector<std::string> keys = {""};
  for (int index = 100; index < 148; ++index) {
    keys.push_back("scope/" + std::to_string(index));
  }
  for (const auto& key : keys) {
    Check(db->Put(leveldb::WriteOptions(), key, std::string("control/") + key + std::string(40, 'x')));
  }
  db->CompactRange(nullptr, nullptr);
  for (const auto& key : keys) {
    std::string value;
    Check(db->Get(leveldb::ReadOptions(), key, &value));
    if (value != std::string("control/") + key + std::string(40, 'x')) return 1;
  }
  auto env = leveldb::Env::Default();
  std::vector<std::string> files;
  Check(env->GetChildren(argv[1], &files));
  leveldb::WritableFile* out = nullptr;
  Check(env->NewWritableFile(std::string(argv[1]) + "/tables.txt", &out));
  const std::unique_ptr<leveldb::WritableFile> dump(out);
  for (const auto& file : files) {
    if (std::filesystem::path(file).extension() == ".ldb") {
      Check(leveldb::DumpFile(env, std::string(argv[1]) + "/" + file, out));
    }
  }
  Check(out->Close());
}
