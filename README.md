# Standalone DDP FedAvg prototype

This prototype combines manual distributed data-parallel (DDP) training
within each client with synchronous federated averaging (FedAvg) across
clients. [client.py](client.py) runs local training, [server.py](server.py)
handles the federated exchange, and [train.py](train.py) assigns ranks and
runs the training rounds.

## Training architecture

One MPI job spans three nodes. The server runs on its own node, and each
client runs one worker on its own node and GPU. Each worker also serves as
its client leader and contributes one trained model per round.

```text
MPI job (3 ranks)
├── fed-server   rank 0   FedAvg server, CPU
├── fed-client1  rank 1   Client 0 worker and leader, one GPU
└── fed-client2  rank 2   Client 1 worker and leader, one GPU
```

1. **Distribute the global model.** Rank 0 broadcasts its model to both
   client leaders.
2. **Train on each client.** Each worker trains its model on its own
   client's data shard and sends its trained parameters to the server.
3. **Aggregate updates.** Each client contributes its trained parameters
   weighted by its share of the total dataset size. Rank 0 sums the
   contributions to form the next global model and can save the final
   model state dict.

## Install

Use Python 3.11 or newer with `venv` and pip, plus an MPI installation that
provides `mpicc`, MPI headers, and `mpiexec`. On a cluster, load the MPI
module before installing and running. The installer creates `.venv`,
installs CUDA 12.6 PyTorch and the Llama and YAML dependencies, and builds
mpi4py against your MPI compiler. Set `TORCH_INDEX_URL` to select a CUDA
wheel index compatible with your driver.
[PyTorch install selector](https://pytorch.org/get-started/locally/) · [mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html)

```bash
cd /home/ahmadhossein/federated-ddp-prototype
./install.sh
```

Set `PYTHON_BIN` to choose the installer interpreter, `VENV_DIR` to choose
the Python environment, and `MPICC` or `MPIEXEC` to select site-specific
MPI binaries. Use a compiler and launcher from the same MPI installation.

## Two GPU clients on separate nodes

### 1. Write the shared YAML configuration

Save this as `two-clients.yaml` in the project directory. The example
uses synthetic data, runs one worker on each client GPU, and runs FedAvg
on the CPU server over MPI.

```yaml
clients: 2
workers_per_client: 1
server_device: cpu
client_device: cuda
transport: mpi
rounds: 2
local_steps: 3
batch_size: 2
output: two-clients.pt
```

All three ranks load the same YAML. The server saves `two-clients.pt` next
to the YAML file.

### 2. Choose the GPU on each client node

On each client node, run `nvidia-smi -L` to find the GPU index or UUID you
want that worker to use. Allocate that GPU through your scheduler if
applicable. When using MPICH/Hydra directly, pass the selected index or UUID
to the client process with `CUDA_VISIBLE_DEVICES`. PyTorch sees that single
visible GPU as `cuda:0`. GPU indices are local to each node, so choosing
GPU 0 on both client nodes still gives each worker a separate GPU.

### 3. Launch one MPI job

For MPICH/Hydra, save the following as `hosts.txt`. Replace these names
with your actual hostnames, keeping the server first. Each entry gets one
rank. If a scheduler manages placement and GPU visibility, use its
equivalent launch options to keep rank 0 on the server and each other
rank on a different client node.
[MPICH Hydra host file documentation](https://github.com/pmodels/mpich/blob/main/doc/wiki/how_to/Using_the_Hydra_Process_Manager.md)

```text
fed-server:1
fed-client1:1
fed-client2:1
```

Start the following from the project directory. The project, YAML file,
and Python environment must be available at the same paths on all nodes.

```bash
client1_gpu=0
client2_gpu=0
python="$PWD/.venv/bin/python"
train="$PWD/train.py"
config="$PWD/two-clients.yaml"

OMP_NUM_THREADS=1 mpiexec -f hosts.txt \
  -n 1 "$python" "$train" --config "$config" : \
  -n 1 -env CUDA_VISIBLE_DEVICES "$client1_gpu" "$python" "$train" --config "$config" : \
  -n 1 -env CUDA_VISIBLE_DEVICES "$client2_gpu" "$python" "$train" --config "$config"
```

The three command segments form one MPI job. The first launches rank 0
and the next two set GPU visibility separately for ranks 1 and 2.
