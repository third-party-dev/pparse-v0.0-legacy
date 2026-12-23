"""Check public TensorRT sample windows and the envelope relationships they support."""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

VECTORS = Path(__file__).with_name("vectors.json")
PAYLOAD_VECTORS = Path(__file__).with_name("payload-vectors.json")
PLAN_TRAILER = bytes.fromhex("99 8b 8d 8b")
PTRT_SIZE_FIELDS = {0: (24, 16), 0x60: (24, 12), 0xEF: (20, 8), 0xF0: (20, 8)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def download_window(url, size, offset, length):
    bounds = f"{offset}-{offset + length - 1}"
    request = Request(f"{url}?phaseb={bounds}", headers={"Range": f"bytes={bounds}"})
    with urlopen(request, timeout=20) as response:
        expected = f"bytes {bounds}/{size}"
        check(response.status == 206 and response.headers.get("Content-Range") == expected,
              f"expected Content-Range {expected}")
        return response.read(length + 1)


def read_windows(name, vector, directory):
    size = vector["size"]
    if "archive" in vector:
        check(directory is not None, "supply --archives for the Netron ZIP fixtures")
        with ZipFile(directory / vector["archive"]) as archive:
            member = archive.getinfo(vector["member"])
            check(member.file_size == size, "ZIP member size mismatch")
            with archive.open(member) as source:
                payload = source.read(size + 1)
        check(len(payload) == size and hashlib.sha256(payload).hexdigest() == vector["sha256"],
              "ZIP member fingerprint mismatch")

    windows = {}
    for offset, length, digest in vector["windows"]:
        check(0 < length <= 4096 and 0 <= offset <= size - length, "invalid evidence window")
        if "archive" in vector:
            chunk = payload[offset:offset + length]
        else:
            chunk = download_window(vector["url"], size, offset, length)
        check(len(chunk) == length and hashlib.sha256(chunk).hexdigest() == digest,
              f"{name}: evidence window mismatch at {offset}")
        windows[offset] = chunk
    return windows


def validate_pe(read, start, length, expected_name):
    check(read(start, 2) == b"MZ", "missing DOS signature")
    pe_offset, = struct.unpack("<I", read(start + 60, 4))
    pe = start + pe_offset
    signature, machine, count = struct.unpack("<4sHH", read(pe, 8))
    check(signature == b"PE\x00\x00" and machine == 0x8664, "unexpected PE fingerprint")
    optional = pe + 24
    optional_size, = struct.unpack("<H", read(pe + 20, 2))
    magic, = struct.unpack("<H", read(optional, 2))
    check(magic == 0x20B and optional_size >= 152, "missing PE32+ data directories")
    export_rva, = struct.unpack("<I", read(optional + 112, 4))
    cert_offset, cert_size = struct.unpack("<II", read(optional + 144, 8))

    sections = []
    for i in range(count):
        entry = optional + optional_size + i * 40
        name, _, rva, raw_size, raw_offset = struct.unpack("<8sIIII", read(entry, 24))
        check(raw_offset + raw_size <= cert_offset, "PE section crosses certificate table")
        sections.append((name.rstrip(b"\x00"), rva, raw_size, raw_offset))
    check({b".nv_fatb", b".nvFatBi"} <= {name for name, *_ in sections},
          "missing NVIDIA PE sections")
    check(max(offset + size for _, _, size, offset in sections) == cert_offset,
          "unexpected end of PE sections")
    check(cert_offset + cert_size == length, "PE extent differs from the NAEL extent")
    recorded_size, revision, cert_type = struct.unpack("<IHH", read(start + cert_offset, 8))
    check((recorded_size, revision, cert_type) == (cert_size, 0x0200, 2),
          "certificate record header mismatch")

    def rva_offset(target, size):
        for _, rva, raw_size, offset in sections:
            if rva <= target and target + size <= rva + raw_size:
                return start + offset + target - rva
        raise ValueError(f"PE RVA {target} is outside the file-backed sections")

    export = read(rva_offset(export_rva, 40), 40)
    name_rva, = struct.unpack_from("<I", export, 12)
    dll_name = expected_name.encode("ascii") + b"\x00"
    check(read(rva_offset(name_rva, len(dll_name)), len(dll_name)) == dll_name,
          "PE export name mismatch")


def validate_envelope(vector, windows):
    size = vector["size"]

    def read(offset, length):
        for start, data in windows.items():
            if start <= offset and offset + length <= start + len(data):
                return data[offset - start:offset - start + length]
        raise ValueError(f"no evidence at {offset} for {length} bytes")

    base = vector["plan_offset"]
    if base:
        json_length, = struct.unpack("<i", read(0, 4))
        check(json_length > 0 and base == 4 + json_length, "wrapper extent mismatch")
        check(isinstance(json.loads(read(4, json_length)), dict), "wrapper JSON is not an object")

    magic, revision = struct.unpack("<4sI", read(base, 8))
    check((magic.decode(), revision) == (vector["magic"], vector["revision"]),
          "outer fingerprint mismatch")
    inner_start, inner_end = base, size
    if magic == b"ftrt":
        count, declared_size = struct.unpack("<QQ", read(base + 8, 16))
        sections = vector["sections"]
        check(revision == 0 and count == len(sections), "directory count or revision mismatch")
        check(declared_size == size - base, "outer size mismatch")
        producer = ".".join(str(byte) for byte in read(base + 24, 4))
        check(producer == vector["producer"], "producer tuple mismatch")
        check(read(base + 28, 4).decode() == vector["word_at_28"], "word at +28 mismatch")

        end = 32 + count * 24
        for index, expected in enumerate(sections):
            tag, observed_zero, offset, length = struct.unpack(
                "<4sIQQ", read(base + 32 + index * 24, 24)
            )
            check([tag.decode(), offset, length] == expected and observed_zero == 0,
                  f"directory entry {index} mismatch")
            check(end <= offset and offset + length <= declared_size - 4,
                  f"directory entry {index} is out of bounds or overlaps")
            check(offset == ((end + 7) & ~7), f"directory entry {index} alignment mismatch")
            if offset > end:
                check(read(base + end, offset - end) == bytes(offset - end), "nonzero section gap")
            end = offset + length
            if tag == b"NGNE":
                inner_start, inner_end = base + offset, base + end
            if tag == b"NAEL" and "dll_name" in vector:
                validate_pe(read, base + offset, length, vector["dll_name"])
        tail = size - 4 - base
        check(tail == ((end + 7) & ~7), "outer trailer alignment mismatch")
        if tail > end:
            check(read(base + end, tail - end) == bytes(tail - end), "nonzero trailer gap")
        check(read(size - 4, 4) == PLAN_TRAILER, "outer trailer mismatch")

    tag, revision = struct.unpack("<4sI", read(inner_start, 8))
    check(tag == b"ptrt" and revision == vector["ptrt"]["revision"], "ptrt fingerprint mismatch")
    header_size, size_offset = PTRT_SIZE_FIELDS[revision]
    body_size, = struct.unpack("<Q", read(inner_start + size_offset, 8))
    check(body_size == inner_end - inner_start - header_size, "ptrt body size mismatch")
    check(read(inner_end - 4, 4).hex() == vector["ptrt"]["trailer_hex"], "ptrt trailer mismatch")


def compare_parser(name, vector, windows, payload_vector=None):
    """Exercise pparse with a reader that has only the recorded windows."""
    import thirdparty.pparse.lib as pparse
    from thirdparty.pparse.lazy.cuda_fatbin import configure_pparser as fatbin_parser
    from thirdparty.pparse.view.tensorrt import TensorRT

    class WindowData(pparse.Data):
        length = vector["size"]

        def peek(self, cursor, length):
            offset = cursor.tell()
            for start, data in windows.items():
                if start <= offset and offset + length <= start + len(data):
                    return data[offset - start:offset - start + length]
            raise ValueError(f"parser requested unrecorded bytes at {offset} for {length} bytes")

    class NGNEView(TensorRT):
        # The cached windows cover NGNE and the PE envelope.
        PARSER_OPTIONS = {"inspect_payload": True}

    view_class = NGNEView if payload_vector else TensorRT
    view = view_class(tolerant=False).from_data(WindowData(), fname=name)
    check(view.complete, f"{name}: incomplete parser result")
    value = view.root_node().value
    header = value["header"]
    check(value["plan_offset"] == vector["plan_offset"], f"{name}: plan offset differs")
    check(header["magic"] == vector["magic"] and header["serialization_revision"] == vector["revision"],
          f"{name}: root header differs")
    if "producer" in vector:
        check(view.metadata["tensorrt_version"] == vector["producer"], f"{name}: producer differs")
        sections = [[s["tag"].decode(), s["plan_offset"], s["length"]] for s in value["sections"]]
        check(sections == vector["sections"], f"{name}: sections differ")
        ngne = next(s for s in value["sections"] if s["tag"] == b"NGNE")
        check(ngne["header"]["serialization_revision"] == vector["ptrt"]["revision"],
              f"{name}: nested revision differs")
        if payload_vector:
            result = ngne["payload"].value
            check(result["located_tensor_count"] == payload_vector["tensor_records"],
                  f"{name}: tensor count differs")
            check(len(result["fatbinaries"]) == payload_vector["fatbinaries"],
                  f"{name}: fatbinary count differs")
            check(result["coverage"]["embedded"] == payload_vector["fatbinary_bytes"],
                  f"{name}: fatbinary coverage differs")
            images = 0
            for child in view._extraction.children():
                if not child.name().startswith("NGNE-"):
                    continue
                fatbin = fatbin_parser()(child).new_result_root()
                fatbin.load()
                images += len(fatbin.value["entries"])
                counts = fatbin.value["coverage"]
                check(counts["embedded"] == 0 and counts["total"] == counts["known"] + counts["opaque"],
                      f"{name}: expected only compressed CUDA entries")
            check(images == payload_vector["fatbinary_entries"], f"{name}: CUDA entry count differs")
            layout = result["weight_layout"]
            check([layout["leading_length"], layout["indexed_length"], len(layout["slots"])]
                  == payload_vector["weight_layout"], f"{name}: weight arena layout differs")
            check(sum(result["coverage"].values()) == result["length"], f"{name}: NGNE coverage differs")
            tensors = {t["name"]: t["dimensions_raw"] for t in result["tensors"]}
            for tensor, dimensions in payload_vector.get("shapes", {}).items():
                check(tensors.get(tensor) == dimensions, f"{name}: shape for {tensor} differs")
            print(f"{name}: {result['located_tensor_count']} tensors, NGNE coverage {result['coverage']}",
                  flush=True)
        check(any(r["name"] == "ftrt trailer" for r in view.regions()), f"{name}: missing outer trailer")
        if "dll_name" in vector:
            check(any(r["kind"] == "embedded" and r["name"] == "NAEL" for r in view.regions()),
                  f"{name}: missing embedded DLL")
    check(any(r["name"] == "ptrt trailer" for r in view.regions())
          == (vector["ptrt"]["trailer_hex"] == "8f8b8d8b"), f"{name}: ptrt trailer differs")
    covered = 0
    for region in view.regions():
        check(region["offset"] == covered, f"{name}: region coverage does not tile")
        covered += region["length"]
    check(covered == vector["size"], f"{name}: size differs")
    coverage = value["coverage"]
    return coverage["known"] + coverage["padding"]


def main():
    vectors = json.loads(VECTORS.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="directory with the two Netron ZIP files")
    parser.add_argument("--pparse", action="store_true", help="also compare the installed pparse parser")
    parser.add_argument("--payload-dir", type=Path,
                        help="directory with the complete, hash-pinned NAME.NGNE section files")
    parser.add_argument("samples", nargs="*", metavar="SAMPLE", help="vector names from vectors.json")
    args = parser.parse_args()
    payload_vectors = json.loads(PAYLOAD_VECTORS.read_text()) if args.payload_dir else {}
    names = args.samples or list(payload_vectors) or [
        name for name, vector in vectors.items() if args.archives or "archive" not in vector
    ]
    for name in names:
        if name not in vectors:
            parser.error(f"unknown sample {name!r}")
        vector = vectors[name]
        windows = read_windows(name, vector, args.archives)
        validate_envelope(vector, windows)
        payload_vector = payload_vectors.get(name)
        if args.payload_dir:
            if payload_vector is None:
                parser.error(f"no payload vector for {name!r}")
            offset, length = next((off, n) for tag, off, n in vector["sections"] if tag == "NGNE")
            with (args.payload_dir / f"{name}.NGNE").open("rb") as source:
                section = source.read(length + 1)
            check(len(section) == length and hashlib.sha256(section).hexdigest() == payload_vector["sha256"],
                  f"{name}: NGNE extent or fingerprint differs")
            windows[vector["plan_offset"] + offset] = section
        if args.pparse or payload_vector:
            envelope = compare_parser(name, vector, windows, payload_vector)
            print(f"OK {name} ({envelope} envelope bytes)", flush=True)
        else:
            print(f"OK {name}", flush=True)


if __name__ == "__main__":
    main()
