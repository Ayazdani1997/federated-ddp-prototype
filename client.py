"""Local data-parallel training, one optimizer replica per worker."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler


class Client:
    def __init__(self, model, dataset, ranks, rank, group, args, device):
        self.model = model
        self.ranks = ranks
        self.group = group
        self.device = device
        self.args = args
        self.sampler = DistributedSampler(
            dataset, num_replicas=len(ranks), rank=ranks.index(rank),
            seed=args.seed, drop_last=True,
        )
        if len(self.sampler) == 0:
            raise ValueError("Each client needs at least one dataset block per worker")
        self.loader = DataLoader(dataset, batch_size=args.batch_size, sampler=self.sampler)
        self.epoch = 0
        self.batches = None
        self.sample_count = len(dataset)

    @torch.no_grad()
    def sync_parameters(self):
        if len(self.ranks) > 1:
            for parameter in self.model.parameters():
                dist.broadcast(parameter, src=self.ranks[0], group=self.group)

    def next_batch(self):
        # Keep the cursor across rounds so short rounds still traverse the shard.
        if self.batches is not None:
            batch = next(self.batches, None)
            if batch is not None:
                return batch
        self.sampler.set_epoch(self.epoch)
        self.epoch += 1
        self.batches = iter(self.loader)
        return next(self.batches)

    def train_round(self):
        self.model.train()
        # FedAvg starts each client round at the global parameters with fresh optimizer state.
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr)
        losses = torch.zeros((), device=self.device)
        for _ in range(self.args.local_steps):
            tokens = self.next_batch().to(self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.args.bf16):
                logits = self.model(tokens[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
            loss.backward()

            # Each worker has the same batch size and sequence length at every step.
            # Both supplied models use all trainable parameters on each forward pass.
            if len(self.ranks) > 1:
                for parameter in self.model.parameters():
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=self.group)
                    parameter.grad.div_(len(self.ranks))

            optimizer.step()
            losses.add_(loss.detach())

        if len(self.ranks) > 1:
            dist.all_reduce(losses, group=self.group)
        return losses.item() / (len(self.ranks) * self.args.local_steps)
