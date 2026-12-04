#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
output_dir=${1:?"usage: build.sh OUTPUT_DIR"}
mkdir -p "$output_dir"

"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC \
  "$source_dir/pack_columns128.cpp" -o "$output_dir/libpack_columns128.so"

if [[ -n "${CUSPARSELT_ROOT:-}" ]]; then
  cuda_home=${CUDA_HOME:-/usr/local/cuda}
  library_dir="$CUSPARSELT_ROOT/lib64"
  [[ -d "$library_dir" ]] || library_dir="$CUSPARSELT_ROOT/lib"
  "${CXX:-c++}" -O3 -std=c++17 -shared -fPIC -I "$cuda_home/include" \
    -I "$CUSPARSELT_ROOT/include" "$source_dir/cslt_search.cpp" \
    -L "$library_dir" -Wl,-rpath,"$library_dir" -lcusparseLt \
    -o "$output_dir/libcslt_search.so"
fi
