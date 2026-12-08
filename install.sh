#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${VENV_DIR:-$project_dir/.venv}"
python_bin="${PYTHON_BIN:-python3}"
mpi_compiler="${MPICC:-mpicc}"
mpi_launcher="${MPIEXEC:-mpiexec}"
torch_index="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"

if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: ./install.sh' \
        'Environment overrides: PYTHON_BIN, VENV_DIR, MPICC, MPIEXEC, TORCH_INDEX_URL.'
    exit 0
fi
if (( $# != 0 )); then
    printf 'Usage: ./install.sh [--help]\n' >&2
    exit 2
fi

for executable in "$python_bin" "$mpi_compiler" "$mpi_launcher"; do
    if ! command -v "$executable" >/dev/null; then
        printf 'Required command not found: %s\n' "$executable" >&2
        exit 1
    fi
done

if [[ ! -x "$venv_dir/bin/python" ]] || ! "$venv_dir/bin/python" -m pip --version >/dev/null 2>&1; then
    "$python_bin" -m venv "$venv_dir"
fi
python="$venv_dir/bin/python"
torch_install_options=()
if "$python" -c 'import torch; raise SystemExit(0 if torch.version.cuda is None else 1)' 2>/dev/null; then
    torch_install_options+=(--force-reinstall)
fi
"$python" -m pip install "${torch_install_options[@]}" --index-url "$torch_index" torch
"$python" - <<'PY'
import torch

if torch.version.cuda is None:
    raise SystemExit("Expected a CUDA build of PyTorch")
PY
"$python" -m pip install numpy transformers sentencepiece protobuf pyyaml
# Build against the site's MPI compiler to use the same runtime as mpiexec.
MPI4PY_BUILD_MPICC="$mpi_compiler" "$python" -m pip install \
    --no-cache-dir --no-binary=mpi4py mpi4py

"$python" - <<'PY'
import torch
import yaml
from mpi4py import MPI
from transformers import AutoModelForCausalLM, AutoTokenizer

print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("MPI:", MPI.Get_library_version().splitlines()[0])
PY
printf 'Installed in %s\n' "$venv_dir"
