# Portable Executable export fixture

GNU Binutils 2.46 can produce these test DLLs from Linux without running
Windows code. Build in an empty scratch directory.

```sh
cat > fixture.s <<'ASM'
.section .data
.global blob
blob:
.quad 4
.ascii "TEST"
.section .text
.global marker
marker: ret
ASM
cat > fixture.def <<'DEF'
LIBRARY fixture
EXPORTS
  __tvm_dev_mblob=blob @3 DATA
  alias=blob @4 DATA
  forwarded=KERNEL32.Sleep @5
  marker @7 NONAME
DEF
sed -e 's/\.global blob/.global _blob/' -e 's/^blob:/_blob:/' \
    -e 's/\.global marker/.global _marker/' -e 's/^marker:/_marker:/' fixture.s > fixture32.s
as --32 fixture32.s -o fixture-32.o
as --64 fixture.s -o fixture-64.o
ld -m i386pe --dll --no-insert-timestamp -e 0 -o fixture-32.dll fixture-32.o fixture.def
ld -m i386pep --dll --no-insert-timestamp -e 0 -o fixture-64.dll fixture-64.o fixture.def
for dll in fixture-32.dll fixture-64.dll; do
    objdump -h -p "$dll"
    pparse pe view --print "$dll"
done
```

The 12 bytes at file offset 0x600 are the little-endian u64 length `4`
followed by `TEST`. Both `__tvm_dev_mblob` and `alias` resolve here.
Compare the section offsets, export RVAs, ordinals, and forwarder with
the [format reference](../../../docs/formats/FORMAT-pe.md).
