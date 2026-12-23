# Mach-O ranges from LLVM-generated libraries

This recipe uses Clang 14.0.6, ld64.lld 22.1.2 and LLVM 14 inspection
tools from a Linux host. It needs no macOS SDK because the payload has no
library dependencies. Generate samples in a scratch directory.

```sh
cat > payload.c <<'C'
const unsigned char __tvm_dev_mblob[] = {4,0,0,0,0,0,0,0,'T','E','S','T'};
int zero_fill;
C
for arch in x86_64 arm64; do
    clang -target "$arch-apple-macos11" -c payload.c -o "$arch.o"
    ld64.lld -arch "$arch" -platform_version macos 11.0 11.0 -dylib \
        -install_name @rpath/payload.dylib -no_uuid -o "$arch.dylib" "$arch.o"
    llvm-nm -n "$arch.dylib"
    llvm-objdump --macho --section-headers --exports-trie "$arch.dylib"
    pparse macho view --print "$arch.dylib"
done
llvm-lipo -create -output universal.dylib x86_64.dylib arm64.dylib
clang -target i386-apple-macos10.6 -c payload.c -o i386.o
ld64.lld -arch arm64 -platform_version macos 13 13 -dylib -fixup_chains \
    -install_name @rpath/payload.dylib -no_uuid -o modern.dylib arm64.o
llvm-objdump --macho --private-headers modern.dylib
llvm-nm -n modern.dylib
```

The exported `___tvm_dev_mblob` points to the little-endian u64 value
`4` followed by `TEST`. The `_zero_fill` symbol has an address in
zero-filled memory and no file range. Compare names, addresses and
section sizes against the [format reference](../../../docs/formats/FORMAT-macho.md).
