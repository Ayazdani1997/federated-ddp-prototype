#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${VENV_DIR:-$project_dir/.venv-openmpi}"
conda_bin="${CONDA_EXE:-conda}"
python_version="${PYTHON_VERSION:-3.11}"
cuda_version="${CUDA_VERSION:-12.6}"

if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: ./install.sh' \
        'Creates a project-local Conda environment with Open MPI and CUDA PyTorch.' \
        'Environment overrides: CONDA_EXE, VENV_DIR, PYTHON_VERSION, CUDA_VERSION.'
    exit 0
fi
if (( $# != 0 )); then
    printf 'Usage: ./install.sh [--help]\n' >&2
    exit 2
fi

if ! command -v "$conda_bin" >/dev/null; then
    printf 'Conda not found. Put conda on PATH or set CONDA_EXE.\n' >&2
    exit 1
fi

if [[ -f "$venv_dir/conda-meta/history" ]]; then
    operation=install
elif [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
    printf '%s exists and is not a Conda environment. Choose another VENV_DIR.\n' \
        "$venv_dir" >&2
    exit 1
else
    operation=create
fi

# Resolve CUDA packages even when installing on a CPU-only server or login node.
CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-$cuda_version}" "$conda_bin" "$operation" \
    --yes --prefix "$venv_dir" --override-channels --channel conda-forge \
    --strict-channel-priority \
    "python=$python_version" "cuda-version=$cuda_version" 'pytorch=*=cuda*' \
    openmpi mpi4py numpy transformers sentencepiece protobuf pyyaml

"$venv_dir/bin/mpirun" --version
"$venv_dir/bin/python" - <<'PY'
import mpi4py
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

mpi4py.rc.initialize = False
from mpi4py import MPI

if torch.version.cuda is None:
    raise SystemExit("Expected a CUDA build of PyTorch")
mpi_version = MPI.Get_library_version().splitlines()[0]
if "Open MPI" not in mpi_version:
    raise SystemExit(f"Expected Open MPI, found: {mpi_version}")

print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("MPI:", mpi_version)
PY
printf 'Installed in %s\n' "$venv_dir"
