#!/bin/bash
# All tests. First run compiles and records (several minutes); --quick skips the 40-layer oracle.
# Needs: g++ with C++20, libcrypto headers, git, patch, and the numpy environment named in ./py. No GPU, no weights.
set -euo pipefail
cd "$(dirname "$0")"
for t in test_vectors test_engram test_fast; do ../py $t.py; done
# Generating private-engine patches is not a public test. Keep validation
# available to engine owners, writing generated files only to the build area.
engine_available=$(../py -c 'import warpgrid_src as ws; print(int(ws.available()))')
if [[ "$engine_available" == 1 ]]; then
    ../py make_patches.py
else
    echo 'SKIPPED: patch validation requires the optional pinned Warpgrid checkout.'
fi
[ "${1:-}" = --quick ] || ../py test_oracle.py
cd ../trackb
../py test_trackb.py
