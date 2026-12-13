#!/bin/sh
# Run from any directory. Requires GCC and binutils with --strip-section-headers.
set -eu
cd "$(dirname "$0")"
mkdir -p out
gcc -shared -fPIC -O1 -o out/m64.so m.c
strip -o out/m64s.so out/m64.so
gcc -c -O1 -o out/m64.o m.c
gcc -m32 -shared -fPIC -nostdlib -O1 -o out/m32.so m.c
gcc -m32 -c -O1 -o out/m32.o m.c
gcc -shared -fPIC -O1 -g -Wl,--compress-debug-sections=zlib -o out/m64z.so m.c
for hash in gnu sysv; do
    gcc -shared -fPIC -O1 "-Wl,--hash-style=$hash,-soname,m.so,-rpath,\$ORIGIN" -o "out/m64-$hash.so" m.c
    objcopy --strip-section-headers "out/m64-$hash.so" "out/m64-$hash-nosh.so"
done
python3 oracle.py out/m64.so out/m64s.so out/m64.o out/m32.so out/m32.o out/m64z.so \
    out/m64-gnu-nosh.so out/m64-sysv-nosh.so
