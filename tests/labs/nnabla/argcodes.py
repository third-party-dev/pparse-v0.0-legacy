#!/usr/bin/env python3
"""Build ``nnabla-nnb-args.json``: the NNB function argument layout for every function id (yannt-ar5).

Inputs, from NNabla 3bad668664c6 (see README.md): ``build-tools/code_generator/api_levels.yaml`` (API level ->
``Name_argcode: function id``) and ``build-tools/code_generator/functions.yaml`` (argument names, types and string
choices). The exporter (``nnablart/nnb.py``) packs a function's arguments after its 20-byte header with
``struct.pack(argcode)`` (native alignment) and only ever drops arguments from the end for a lower API level, so an id's
argument names are the prefix of the current list whose pack formats spell its code. Codes for which that prefix does
not exist keep positional names.

Usage: python3 -I argcodes.py LAB_DIR OUTPUT_JSON
"""

import json
import sys

import yaml

# nnabla/utils/converter/utils.py type_to_pack_format at 3bad668
PACK = {"bool": "B", "double": "f", "float": "f", "int64": "i", "repeated int64": "iI", "Shape": "iI", "string": "i",
        "Communicator": "C"}  # fmt: skip


def main(lab: str, output: str) -> None:
    with open(f"{lab}/api_levels.yaml") as f:
        levels = yaml.safe_load(f)
    with open(f"{lab}/functions.yaml") as f:
        catalog = yaml.safe_load(f)
    functions = {name: info for group in catalog.values() for name, info in group.items()}
    table = {}
    for level in sorted(levels):
        for unique, function_id in levels[level].items():
            name, code = unique.split("_", 1)
            code = "" if code == "Empty" else code
            spelled, arguments = "", []
            for argument, info in (functions.get(name, {}).get("arguments") or {}).items():
                if spelled == code:
                    break
                spelled += PACK.get(info["type"], "?")
                entry = {"name": argument, "type": info["type"]}
                if info["type"] == "string":
                    entry["values"] = list(info.get("available_values") or [])
                arguments.append(entry)
            table[str(function_id)] = {"name": name, "code": code, "level": level,
                                       "arguments": arguments if spelled == code else None}  # fmt: skip
    with open(output, "w") as f:
        json.dump(dict(sorted(table.items(), key=lambda item: int(item[0]))), f, indent=1, sort_keys=False)
        f.write("\n")
    unnamed = sorted(entry["name"] + "_" + entry["code"] for entry in table.values() if entry["arguments"] is None)
    print(f"{len(table)} function ids, {len(unnamed)} without argument names: {', '.join(unnamed)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
