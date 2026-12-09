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

Install Conda first, then run the installer from the project directory.
It creates a Conda environment at `.venv-openmpi` inside the repository
with Python 3.11, Open MPI, mpi4py, CUDA 12.6 PyTorch, and the training
dependencies. The installer uses conda-forge and can resolve the CUDA
packages on a CPU-only server. Choose a CUDA version supported by the
drivers on the GPU nodes.
[Conda project-local environments](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) · [conda-forge CUDA packages](https://conda-forge.org/docs/user/cuda/)

```bash
cd /home/ahmadhossein/federated-ddp-prototype
./install.sh
```

Set `CONDA_EXE` to select the Conda executable, `PYTHON_VERSION` or
`CUDA_VERSION` to select package versions, and `VENV_DIR` to choose another
environment path. An existing Python `venv` can stay in `.venv`.
`./run.sh` uses the Open MPI launcher from `.venv-openmpi` by default.
For a multi-node run, use the explicit placement commands below.

Make the same environment available at the same absolute path on every
node. Use matching Open MPI versions and ensure the launch node can reach
the other nodes over SSH when running outside a cluster scheduler.
[Open MPI SSH launch prerequisites](https://docs.open-mpi.org/en/main/launching-apps/ssh.html)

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
applicable. Pass the selected index or UUID to the client process with
`CUDA_VISIBLE_DEVICES`. PyTorch sees that single visible GPU as `cuda:0`.
GPU indices are local to each node, so choosing GPU 0 on both client nodes
gives each worker a separate GPU.

### 3. Launch one MPI job

Replace `fed-server`, `fed-client1`, and `fed-client2` with the real
hostnames. Run the command once from the project directory. The project,
YAML file, and Conda environment must be available at the paths shown on
all three nodes.
[Open MPI launcher documentation](https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man1/mpirun.1.html)

```bash
client1_gpu=0
client2_gpu=0
env_dir="$PWD/.venv-openmpi"
python="$env_dir/bin/python"
train="$PWD/train.py"
config="$PWD/two-clients.yaml"

OMP_NUM_THREADS=1 "$env_dir/bin/mpirun" \
  --host fed-server  -n 1 "$python" "$train" --config "$config" : \
  --host fed-client1 -n 1 env CUDA_VISIBLE_DEVICES="$client1_gpu" "$python" "$train" --config "$config" : \
  --host fed-client2 -n 1 env CUDA_VISIBLE_DEVICES="$client2_gpu" "$python" "$train" --config "$config"
```

The three command segments form one MPI job. The first launches rank 0
and the next two set GPU visibility separately for ranks 1 and 2.

## One client with two GPU workers

This example places the CPU server on one node and both workers of a
single client on another node. Each worker is an MPI process with its
own GPU.

```text
MPI job (3 ranks)
├── fed-server  rank 0  FedAvg server, CPU
└── fed-client
    ├── rank 1  Worker 0 and client leader, first visible GPU
    └── rank 2  Worker 1, second visible GPU
```

Save this configuration as `two-workers.yaml` in the project directory.
The two workers average gradients within the client using NCCL. The client
leader exchanges model parameters with the CPU server using MPI.

```yaml
clients: 1
workers_per_client: 2
server_device: cpu
client_device: cuda
transport: mpi
master_addr: fed-server
master_port: 29500
output: two-workers.pt
```

Set `master_addr` to the server's reachable hostname or IP and choose a free
TCP port the client node can reach. Replace `fed-server` and `fed-client` with
your actual hostnames. From the project directory, launch the server and
both workers as one MPI job.

```bash
env_dir="$PWD/.venv-openmpi"
python="$env_dir/bin/python"
train="$PWD/train.py"
config="$PWD/two-workers.yaml"
client_gpus=0,1

OMP_NUM_THREADS=1 "$env_dir/bin/mpirun" \
  --host fed-server -n 1 "$python" "$train" --config "$config" : \
  --host fed-client:2 -n 2 env CUDA_VISIBLE_DEVICES="$client_gpus" "$python" "$train" --config "$config"
```

Both client workers see the same GPU list. The launcher assigns rank 1
to the first GPU and rank 2 to the second. For example, set
`client_gpus=2,3` to use physical GPUs 2 and 3 on the client node. PyTorch
sees those selected GPUs as `cuda:0` and `cuda:1`. The
`workers_per_client` setting applies uniformly to every client.
