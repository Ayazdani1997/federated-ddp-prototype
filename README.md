# Standalone DDP FedAvg prototype

This prototype combines manual distributed data-parallel (DDP) training
within each client with synchronous federated averaging (FedAvg) across
clients. [client.py](client.py) runs local training, [server.py](server.py)
handles the federated exchange, and [train.py](train.py) assigns ranks and
runs the training rounds.

## Training architecture

The MPI job uses one process for the server and one process per worker.
`--clients` sets the number of client groups. `--workers-per-client` sets
the number of model replicas training on each client's data shard. The
first worker in each group also serves as its leader.

The default layout uses two clients with two workers each, for five MPI ranks.

```text
MPI job
├── Server (rank 0)
├── Client 0 group
│   ├── Worker 0 (rank 1, leader)
│   └── Worker 1 (rank 2)
└── Client 1 group
    ├── Worker 0 (rank 3, leader)
    └── Worker 1 (rank 4)
```

Local DDP collectives run separately within ranks 1–2 and ranks 3–4. The
federated exchange uses a separate group with ranks 0, 1, and 3, so each
client contributes one trained model per round. With one worker per client,
that worker is the leader and trains without local gradient synchronization.

| Operation | Participants | Transport |
| --- | --- | --- |
| Rank assignment and sample counts | MPI job and leader communicator | MPI |
| Model broadcast and gradient averaging within a client | That client's workers | Gloo on CPU, NCCL on CUDA |
| Global model broadcast and weighted parameter reduction | Rank 0 and the client leaders | MPI or NCCL, selected by `--transport` |

1. **Distribute the global model.** Rank 0 broadcasts its parameters to the
   client leaders. Each leader broadcasts them within its own group.
2. **Train within each client.** Workers compute next-token loss and gradients
   on different batches from their shared client shard. At each step they
   sum their gradients with `all_reduce(SUM)`, divide by the worker count,
   and apply the same AdamW step to every replica. AdamW starts fresh each
   round. The sampler keeps its position across rounds and drops the shard
   remainder to give all workers matching batch sizes.
3. **Aggregate across clients.** Each leader scales its trained parameters
   by its client's full shard size divided by the total across clients.
   Rank 0 sums those contributions to form the next global model.

The optional final checkpoint contains the server's model state dict.

## Shared YAML configuration

[train.yaml](train.yaml) defines the rank layout, device placement, transport,
training settings, and input/output paths for the whole job. Pass it to
`./run.sh --config train.yaml`. The launcher uses the same configuration as
the ranks to calculate the MPI world size. Command-line options override
YAML values. YAML paths are relative to the configuration file's directory,
and command-line paths are relative to your current directory.

`server_device` selects the server's device. `client_device` selects the
device type for all workers. Both accept `cpu` or `cuda`. The server also
accepts `auto`, which selects CPU for MPI and CUDA for NCCL.

| Federated transport | Server | Client workers |
| --- | --- | --- |
| `mpi` | CPU or CUDA | CPU or CUDA |
| `nccl` | CUDA | CUDA |

MPI exchanges FP32 chunks through host buffers, including when the server
runs on CUDA. Local client groups still use Gloo on CPU or NCCL on CUDA.
NCCL federated exchange requires one GPU per CUDA rank, including rank 0.

## Install and run a CPU smoke test

Use Python 3.11 or newer with `venv` and pip, plus an MPI installation that
provides `mpicc`, MPI headers, and `mpiexec`. On a cluster, load the MPI
module before installing and running. The installer creates `.venv`, installs
CUDA 12.6 PyTorch and the Llama and YAML dependencies, and builds mpi4py
against your MPI compiler. The CUDA build also runs CPU jobs. Set
`TORCH_INDEX_URL` to select a CUDA wheel index compatible with your driver.
[PyTorch install selector](https://pytorch.org/get-started/locally/) · [mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html)

```bash
cd /home/ahmadhossein/federated-ddp-prototype
./install.sh
./run.sh --config train.yaml
```

`run.sh` forwards training arguments to `train.py` and computes the required
rank count as `1 + clients × workers_per_client`. The defaults launch five
ranks and run two rounds on synthetic data. Use `./run.sh --help` to see the
training options. Paths supplied on the command line are relative to your
current directory unless they are absolute.

Set `PYTHON_BIN` to choose the installer interpreter, `VENV_DIR` to change
the environment used by both scripts, and `MPICC` or `MPIEXEC` to select
site-specific MPI binaries. Use a compiler and launcher from the same MPI
installation.

## Local Llama-400M run

Set the model and data paths in a copy of `train.yaml`, or pass them on the
command line as shown below. Use the environment created by `install.sh`.

The example below assumes five GPUs on one host and a CUDA PyTorch build
with NCCL and Gloo. The model directory must contain the model weights,
config, and tokenizer. Each worker reads the same data file, tokenizes a
bounded prefix, and deterministically builds its client's disjoint shard.
The loader accepts one document per text line or the configured text field
per JSONL record, with optional gzip compression.

```bash
./run.sh --config train.yaml \
  --server-device cuda --client-device cuda --transport nccl \
  --clients 2 --workers-per-client 2 --rounds 2 --local-steps 2 \
  --model-dir /home/ahmadhossein/Llama-3.2-400M-Instruct-85k \
  --data /home/ahmadhossein/c4/en/c4-train.00000-of-01024.json.gz \
  --max-documents 128 --sequence-length 128 --batch-size 1 \
  --bf16 --gradient-checkpointing --output llama400m-fedavg.pt
```

Use `--server-device cpu --transport mpi` for a CPU server and four GPU
workers.

## Running across separate nodes

Launch one MPI job across all nodes. For two clients with two workers each,
the server node hosts rank 0 and each client node hosts one complete client
group.

```text
MPI job (5 ranks)
├── fed-server  rank 0    Server
├── fed-client1 ranks 1–2 Client 0 group (rank 1 leads)
└── fed-client2 ranks 3–4 Client 1 group (rank 3 leads)
```

For MPICH/Hydra, create a file named `hosts.txt` with the following entries.
Replace the names with your allocated or reachable hostnames. Use your
MPI launcher's equivalent placement options on other MPI implementations.
[MPICH Hydra host file documentation](https://github.com/pmodels/mpich/blob/main/doc/wiki/how_to/Using_the_Hydra_Process_Manager.md)

```text
fed-server:1
fed-client1:2
fed-client2:2
```

Run from the project directory with the project's Python environment and
the same project path available on every node. For Llama training, set
`model_dir` to the same checkpoint path on all nodes, and make the configured
`data` path available on the client nodes. Set `master_addr` to the rank 0
node's hostname or IP as seen from the clients, and choose a free rendezvous
port on that node that the other ranks can reach.

**CPU server and GPU clients.** Each client node needs two GPUs. MPI
exchanges model parameters across nodes, and NCCL synchronizes gradients
within each client group.

```bash
OMP_NUM_THREADS=1 mpiexec -f hosts.txt -n 5 "$PWD/.venv/bin/python" "$PWD/train.py" \
  --config "$PWD/train.yaml" --master-addr fed-server --master-port 29500 \
  --server-device cpu --client-device cuda --transport mpi \
  --output multinode-mpi.pt
```

**GPU server and GPU clients.** Use the same placement with one additional GPU
on the server node. NCCL exchanges model parameters across nodes as well as
synchronizing gradients within each client group.

```bash
OMP_NUM_THREADS=1 mpiexec -f hosts.txt -n 5 "$PWD/.venv/bin/python" "$PWD/train.py" \
  --config "$PWD/train.yaml" --master-addr fed-server --master-port 29500 \
  --server-device cuda --client-device cuda --transport nccl \
  --output multinode-nccl.pt
```

With the supplied YAML, both commands use synthetic data. For a CPU-only
multi-node smoke test, use the first command with `--client-device cpu`.
Each CUDA rank needs a distinct GPU. With shared GPU visibility, ranks use
GPUs in node-local CUDA rank order. With one GPU visible per rank, each rank
uses its sole visible device.

## Model memory

This is synchronous full-parameter training. Each worker holds the full model,
gradients, and optimizer state. The loop reduces gradients individually, and
the exchange assumes the supplied models' dense parameters and fixed,
non-trained buffers. Use `./run.sh --help` for the remaining options.
