#!/bin/sh
# Build llama.cpp's rpc-server (and llama-server) at a pinned commit, so every machine runs the same code.
# Usage: ./build-rpc.sh [BUILD_DIR]      env: COMMIT (default below), BACKEND=metal|cuda|cpu (default metal on macOS)
# macOS and Linux. For Windows use build-rpc.ps1 (untested).
set -eu
COMMIT=${COMMIT:-cd959bae9}      # the commit of the Homebrew llama.cpp 0.9.0 (build 12110) on the MacBook Pro
dir=${1:-"$HOME/llama.cpp-rpc"}
backend=${BACKEND:-$( [ "$(uname)" = Darwin ] && echo metal || echo cpu )}

[ -d "$dir/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$dir"
cd "$dir"
git fetch --quiet origin
if ! git cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
  echo "commit $COMMIT not found in $dir; set COMMIT to a commit that exists" >&2
  exit 1
fi
git checkout --quiet "$COMMIT"

flags="-DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release"
case "$backend" in
  metal) flags="$flags -DGGML_METAL=ON" ;;
  cuda)  flags="$flags -DGGML_CUDA=ON" ;;
  cpu)   ;;
  *) echo "BACKEND must be metal, cuda or cpu" >&2; exit 2 ;;
esac
cmake -B build $flags
# At commit cd959bae9 the RPC worker target is `ggml-rpc-server` (older llama.cpp called it `rpc-server`);
# the built binary is build/bin/ggml-rpc-server. If you move COMMIT, re-check the target name.
cmake --build build --config Release -j 4 --target ggml-rpc-server llama-server
echo "built $COMMIT ($backend) in $dir/build/bin"
"$dir/build/bin/llama-server" --version 2>&1 | head -2
echo "start a worker (this machine; the LAN address, never the open internet):"
echo "  $dir/build/bin/ggml-rpc-server --host <this-machine-LAN-ip> --port 50052"
