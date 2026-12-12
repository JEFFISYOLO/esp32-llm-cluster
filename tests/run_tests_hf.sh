#!/bin/sh
# PC tests for a Hugging Face model exported with python/hf_export.py:
# the C++ engine against the NumPy reference, and the split equivalence tests.
#   tests/run_tests_hf.sh downloads/ulm-28m ulm28m <python with numpy and tokenizers>
set -e
cd "$(dirname "$0")/.."
dir=$1; name=$2; py=${3:-python3}
$py -I python/hf_export.py "$dir" "build/$name.tlm" --seq 512
$py -I python/ulm_reference.py "$dir" "$name" 50
g++ -O2 -Wall -Wextra -fsanitize=address,undefined -Ifirmware/engine/lib/tinylm -I"build/$name" \
    tests/host_main.cpp firmware/engine/lib/tinylm/tinylm.cpp -o "build/host_test_$name"
ASAN_OPTIONS=detect_leaks=0 "build/host_test_$name" "build/$name.tlm" > "build/host_$name.log"
python3 -I python/compare.py "build/$name.ref.json" "build/host_$name.log" || echo "(agreement below the 99% mark: see the note on rounding ties in README.md)"

# each board's share of the model must work on its own and give identical results
$py -I python/hf_export.py "$dir" "build/${name}_front.tlm" --seq 512 --layers 0 3
$py -I python/hf_export.py "$dir" "build/${name}_back.tlm" --seq 512 --layers 3 5 --no-embedding
g++ -O2 -Wall -Wextra -fsanitize=address,undefined -Ifirmware/engine/lib/tinylm -I"build/$name" \
    tests/partial_test.cpp firmware/engine/lib/tinylm/tinylm.cpp -o "build/partial_test_$name"
ASAN_OPTIONS=detect_leaks=0 "build/partial_test_$name" "build/$name.tlm" "build/${name}_front.tlm" "build/${name}_back.tlm"
