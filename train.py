"""Launch one server and multiple groups of client workers under mpiexec."""

import argparse
from datetime import timedelta
from pathlib import Path
import traceback

import torch
import torch.distributed as dist

from client import Client
from workload import LlamaLM, TinyLM, load_blocks


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="Shared YAML settings for this run")
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--workers-per-client", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--local-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size per worker")
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--client-device", "--device", dest="client_device",
                        choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--server-device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Auto selects CUDA for NCCL and CPU for MPI")
    parser.add_argument("--transport", choices=("mpi", "nccl"), default="mpi")
    parser.add_argument("--master-addr", help="Rank 0 address reachable from every rank")
    parser.add_argument("--master-port", type=int, default=0, help="0 chooses a free port")
    parser.add_argument("--chunk-elements", type=int, default=2**20)
    parser.add_argument("--model-dir", type=Path, help="Local HF model weights and tokenizer")
    parser.add_argument("--data", type=Path, help="Text or JSONL file, optionally gzipped")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--max-documents", type=int, default=1000)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction,
                        default=False, help="Use BF16 CUDA autocast on clients")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--output", type=Path, help="Final server model state_dict path")
    parser.add_argument("--print-world-size", action="store_true", help=argparse.SUPPRESS)
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config", type=Path)
    config, _ = config_parser.parse_known_args()
    args = parser.parse_args(namespace=load_config_defaults(parser, config.config))
    for name in ("clients", "workers_per_client", "rounds", "local_steps",
                 "batch_size", "sequence_length", "chunk_elements", "max_documents"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if (args.model_dir is None) != (args.data is None):
        parser.error("--model-dir and --data must be supplied together")
    if args.server_device == "auto":
        args.server_device = "cuda" if args.transport == "nccl" else "cpu"
    if args.transport == "nccl" and (args.client_device != "cuda" or args.server_device != "cuda"):
        parser.error("--transport nccl requires CUDA on both the server and the clients")
    if args.bf16 and args.client_device != "cuda":
        parser.error("--bf16 requires --client-device cuda")
    return args


def load_config_defaults(parser, path):
    defaults = argparse.Namespace()
    if path is None:
        return defaults

    import yaml

    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"{path}: {exc}")
    if not isinstance(config, dict):
        parser.error(f"{path}: expected a mapping of training settings")

    actions = {action.dest: action for action in parser._actions
               if action.dest not in {"help", "config", "print_world_size"}}
    for key, value in config.items():
        action = actions.get(key)
        if action is None:
            parser.error(f"{path}: unknown setting {key!r}")
        if value is None and action.default is None:
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            expected = (bool,)
        elif action.type is float:
            expected = (int, float)
        elif action.type is int:
            expected = (int,)
        else:
            expected = (str,)
        if type(value) not in expected or (
            action.choices is not None and value not in action.choices
        ):
            parser.error(f"{path}: invalid value {value!r} for {key!r}")
        if action.type is Path:
            value = path.absolute().parent / value
        setattr(defaults, key, value)
    return defaults


def required_ranks(args):
    return 1 + args.clients * args.workers_per_client


def select_device(world, use_cuda):
    from mpi4py import MPI

    shared = world.Split_type(MPI.COMM_TYPE_SHARED)
    cuda_ranks = shared.allgather(use_cuda)
    local_index = sum(cuda_ranks[:shared.rank])
    shared.Free()
    if not use_cuda:
        torch.set_num_threads(1)
        return torch.device("cpu")
    visible = torch.cuda.device_count()
    # Support schedulers that expose one distinct GPU to each rank.
    index = 0 if visible == 1 else local_index
    if index >= visible:
        raise RuntimeError(f"Rank {world.rank} needs CUDA device {index}, sees {visible} GPUs")
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


def setup_groups(world, args, client_ranks, leader_ranks):
    if args.workers_per_client == 1 and args.transport == "mpi":
        return None, None

    from mpi4py import MPI

    timeout = timedelta(minutes=10)
    address = args.master_addr or world.bcast(
        MPI.Get_processor_name() if world.rank == 0 else None, root=0
    )
    if world.rank == 0:
        store = dist.TCPStore(address, args.master_port, world.size, True,
                              timeout=timeout, wait_for_workers=False)
    port = world.bcast(store.port if world.rank == 0 else None, root=0)
    if world.rank != 0:
        store = dist.TCPStore(address, port, world.size, False, timeout=timeout)
    dist.init_process_group("gloo", store=store, rank=world.rank, world_size=world.size,
                            timeout=timeout)

    client_group = None
    if args.workers_per_client > 1:
        backend = "nccl" if args.client_device == "cuda" else "gloo"
        for ranks in client_ranks:
            group = dist.new_group(ranks, backend=backend, timeout=timeout)
            if world.rank in ranks:
                client_group = group

    federated_group = None
    if args.transport == "nccl":
        federated_group = dist.new_group(leader_ranks, backend="nccl", timeout=timeout)
    return client_group, federated_group


def run(world, args):
    from mpi4py import MPI
    from server import FederatedExchange

    rank = world.rank
    is_server = rank == 0
    workers = args.workers_per_client
    if world.size != required_ranks(args):
        raise ValueError(f"Launch exactly {required_ranks(args)} MPI ranks")
    client_ranks = [list(range(1 + i * workers, 1 + (i + 1) * workers))
                    for i in range(args.clients)]
    leader_ranks = [0] + [ranks[0] for ranks in client_ranks]
    is_leader = rank in leader_ranks
    leaders = world.Split(0 if is_leader else MPI.UNDEFINED, rank)
    role_device = args.server_device if is_server else args.client_device
    device = select_device(world, role_device == "cuda")
    client_group, federated_group = setup_groups(world, args, client_ranks, leader_ranks)

    torch.manual_seed(args.seed)
    model = TinyLM() if args.model_dir is None else LlamaLM(args, is_server)
    model.to(device)
    client = None
    if not is_server:
        client_id = (rank - 1) // workers
        dataset = load_blocks(args, client_id)
        client = Client(model, dataset, client_ranks[client_id], rank, client_group, args, device)

    if is_leader:
        exchange = FederatedExchange(
            leaders, federated_group, args.transport, args.chunk_elements,
            0 if is_server else client.sample_count,
        )
        if is_server:
            print(f"server transport={args.transport} server_device={args.server_device} "
                  f"client_device={args.client_device} client_samples={exchange.sample_counts[1:]}",
                  flush=True)

    for round_number in range(1, args.rounds + 1):
        if is_leader:
            exchange.broadcast(model)
        if client is not None:
            client.sync_parameters()
            loss = client.train_round()
            if is_leader:
                print(f"client={client_id} round={round_number} loss={loss:.4f}", flush=True)
        if is_leader:
            exchange.aggregate(model)
        if is_server:
            print(f"server round={round_number} aggregated", flush=True)

    if is_server and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_model = model if args.model_dir is None else model.model
        torch.save(checkpoint_model.cpu().state_dict(), args.output)
        print(f"server saved {args.output}", flush=True)

    world.Barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
    if is_leader:
        leaders.Free()


if __name__ == "__main__":
    args = parse_args()
    if args.print_world_size:
        print(required_ranks(args))
        raise SystemExit(0)

    from mpi4py import MPI

    world = MPI.COMM_WORLD
    try:
        run(world, args)
    except Exception:
        traceback.print_exc()
        world.Abort(1)
