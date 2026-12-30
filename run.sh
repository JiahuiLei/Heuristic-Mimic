#!/usr/bin/env bash
# Installs what is missing into this folder, builds the controller, simulates a dance and renders it: bash run.sh [dance_48|dance_50|dance_54|dance_81]
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f .venv/ready ]]; then
    python3 -m venv .venv
    .venv/bin/pip install --quiet --disable-pip-version-check -r simulation/requirements.txt
    touch .venv/ready
fi

if [[ ! -x build/controller ]]; then
    mkdir -p build
    if [[ ! -d build/eigen-3.4.0 ]]; then
        echo "Downloading Eigen 3.4.0 (headers only)"
        .venv/bin/python - <<'PY'
import tarfile, urllib.request
urllib.request.urlretrieve("https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz", "build/eigen.tar.gz")
tarfile.open("build/eigen.tar.gz").extractall("build", filter="data")
PY
    fi
    echo "Compiling the controller, one to three minutes"
    cpp=controller/cpp
    flags=(-std=c++17 -O3 -march=native -fopenmp -pthread -I$cpp -isystem build/eigen-3.4.0 -Wno-unused-result
           -DCODEMIMIC_PORTABLE -DEIGEN_DONT_PARALLELIZE -DEIGEN_RUNTIME_NO_MALLOC)
    g++ "${flags[@]}" -ffast-math -c $cpp/online/search.cc -o build/search.o
    # Contracted multiply-adds would change the contacts the solver chooses.
    flags+=(-ffp-contract=off)
    for unit in portable mpc controller arm_clearance window_reference planner; do
        g++ "${flags[@]}" -c $cpp/online/$unit.cc -o build/$unit.o
    done
    g++ "${flags[@]}" -DCODEMIMIC_SOURCE_SHA='"v0.3"' -c controller/runtime/runtime.cc -o build/runtime.o
    g++ -fopenmp -pthread build/*.o -o build/controller
fi

motion=${1:-dance_54}
.venv/bin/python simulation/simulate.py --motion "$motion" --video "output/$motion.mp4"
