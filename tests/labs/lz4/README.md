# lz4 codec fixtures (TASK-102)

`gen.py` writes the LZ4 frames in `tests/data/lz4/` with the reference `lz4` command line tool
(v1.9.4, Alpine 3.20 `apk add lz4`), run in docker. It never uses pparse. The inputs are
generated deterministically by the script. Only the frames and `manifest.json` (size and sha256 of
each decoded output) are committed; `tests/unit/test_codec_lz4.py` checks the pure-Python codec
against them.

```sh
python3 -I tests/labs/lz4/gen.py   # needs docker and network access (image and package)
```

Coverage of the frame options, by fixture:

| Fixture | lz4 options | What it exercises |
| --- | --- | --- |
| `small.lz4`, `empty.lz4` | default | one tiny block; a frame with no blocks |
| `text-default.lz4` | default (4 MiB blocks) | content checksum |
| `text-b4-independent.lz4` | `-B4 -BI` | independent 64 KiB blocks |
| `text-b4-linked.lz4`, `text-hc-linked.lz4` | `-B4 -BD`, `-9 -B4 -BD` | linked blocks (matches into the previous 64 KiB) |
| `text-b4-blockcrc-size.lz4` | `-B4 -BX --content-size` | block checksums, content size |
| `text-b4-nocrc.lz4` | `-B4 --no-frame-crc` | no content checksum |
| `text-b5-blockcrc.lz4` | `-B5 -BX` | 256 KiB blocks with checksums |
| `rand-b4.lz4` | `-B4` | stored (uncompressed) blocks |
| `zeros-b4.lz4` | `-B4` | long matches, high ratio |
| `small-legacy.lz4` | `-l` | legacy frame format (reported unsupported) |

Observation: lz4 1.9.4 writes independent blocks whenever `-BX` is given, even with `-BD` (FLG
`0x74` for `-B5 -BD -BX` in any option order). So no fixture has linked blocks with block
checksums. The decoder treats the two flags independently; the unit tests build such frames by
hand where needed.
