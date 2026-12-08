"""Synchronous, sample-weighted FedAvg over a server-and-leaders communicator."""

import torch
import torch.distributed as dist
from mpi4py import MPI


class FederatedExchange:
    def __init__(self, leaders, group, transport, chunk_elements, sample_count):
        self.leaders = leaders
        self.group = group
        self.transport = transport
        self.chunk_elements = chunk_elements
        self.is_server = leaders.rank == 0
        self.sample_counts = leaders.allgather(sample_count)
        self.weight = sample_count / sum(self.sample_counts)

    def chunks(self, model):
        for parameter in model.parameters():
            yield from parameter.view(-1).split(self.chunk_elements)

    @torch.no_grad()
    def broadcast(self, model):
        for chunk in self.chunks(model):
            if self.transport == "nccl":
                dist.broadcast(chunk, src=0, group=self.group)
            else:
                host = chunk.cpu()
                self.leaders.Bcast(host.numpy(), root=0)
                if not self.is_server:
                    chunk.copy_(host)

    @torch.no_grad()
    def aggregate(self, model):
        # A weighted sum of client model parameters implements FedAvg directly.
        # The server contributes zero and writes the reduced result into its model.
        for chunk in self.chunks(model):
            if self.transport == "nccl":
                weighted = torch.zeros_like(chunk) if self.is_server else chunk * self.weight
                dist.reduce(weighted, dst=0, op=dist.ReduceOp.SUM, group=self.group)
                if self.is_server:
                    chunk.copy_(weighted)
            else:
                if self.is_server:
                    host = chunk.cpu().zero_()
                    self.leaders.Reduce(MPI.IN_PLACE, host.numpy(), op=MPI.SUM, root=0)
                    if chunk.is_cuda:
                        chunk.copy_(host)
                else:
                    weighted = chunk.cpu().mul(self.weight)
                    self.leaders.Reduce(weighted.numpy(), None, op=MPI.SUM, root=0)
