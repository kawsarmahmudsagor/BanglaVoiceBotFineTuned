#!/usr/bin/env bash
# Builds tinyasr's native library for the "tinyasr" speech-to-text models: ~/.cache/tinyasr/libtinyasr.so
# Needs git, a C linker and Rust (https://rustup.rs: a user-level install is enough). Takes about a minute.
set -euo pipefail
REV=caecfc07cc1ebc5cc13337642ae7641c56455a6d   # library API version 10, which voicebot/bn/tinyasr_stt.py expects
DIR="${TINYASR_DIR:-$HOME/.cache/tinyasr}"
export PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null || { echo "Rust is missing: see https://rustup.rs" >&2; exit 1; }
mkdir -p "$DIR"
[ -d "$DIR/src/.git" ] || git clone -q https://github.com/dkaraush/tinyasr.git "$DIR/src"
cd "$DIR/src"
git cat-file -e "$REV^{commit}" 2>/dev/null || git fetch -q origin
git checkout -q "$REV"
# native: uses this CPU's instructions, so build on the machine that runs it
RUSTFLAGS="-C target-cpu=native" cargo rustc --release --features c-api --crate-type cdylib
cp target/release/libtinyasr.so "$DIR/libtinyasr.so.new"
mv -f "$DIR/libtinyasr.so.new" "$DIR/libtinyasr.so"   # a running agent keeps the old file
echo "built $DIR/libtinyasr.so"
