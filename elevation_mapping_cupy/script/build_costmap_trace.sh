#!/bin/bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp ./_costmap_trace.so.XXXXXX)
trap 'rm -f "$tmp"' EXIT
g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -shared -fPIC costmap_trace.cpp -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" _costmap_trace.so
