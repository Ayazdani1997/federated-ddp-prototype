#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="${VENV_DIR:-$project_dir/.venv-openmpi}"

if [[ ! -x "$venv_dir/bin/python" ]]; then
    printf 'Python not found at %s. Run %s/install.sh or set VENV_DIR.\n' \
        "$venv_dir/bin/python" "$project_dir" >&2
    exit 1
fi
venv_dir="$(cd -- "$venv_dir" && pwd)"
python="$venv_dir/bin/python"
mpi_launcher="${MPIEXEC:-$venv_dir/bin/mpirun}"

for arg in "$@"; do
    if [[ "$arg" == "--help" || "$arg" == "-h" ]]; then
        exec "$python" "$project_dir/train.py" --help
    fi
done

if ! command -v "$mpi_launcher" >/dev/null; then
    printf 'MPI launcher not found: %s\n' "$mpi_launcher" >&2
    exit 1
fi

ranks="$("$python" "$project_dir/train.py" --print-world-size "$@")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "$mpi_launcher" -n "$ranks" "$python" "$project_dir/train.py" "$@"
