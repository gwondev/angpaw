#!/bin/sh
# builds the runtime with stock clang + wasm-ld, no emscripten
set -e
clang --target=wasm32 -O3 -msimd128 -mbulk-memory -ffast-math -nostdlib -fno-builtin-memset -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all -Wl,-z,stack-size=65536 -Wl,--max-memory=268435456 -o "${1:-pawnet.wasm}" "$(dirname "$0")/pawnet.c"
