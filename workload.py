"""A small synthetic workload and a local Hugging Face Llama workload."""

import gzip
import json
from itertools import islice

import torch
from torch import nn


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(64, 32)
        self.output = nn.Linear(32, 64)

    def forward(self, tokens):
        return self.output(self.embedding(tokens))


class LlamaLM(nn.Module):
    def __init__(self, args, is_server):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True,
        ).float()
        self.model.config.use_cache = False
        if args.gradient_checkpointing and not is_server:
            self.model.gradient_checkpointing_enable()

    def forward(self, tokens):
        return self.model(input_ids=tokens, use_cache=False).logits


def load_blocks(args, client_id):
    block_size = args.sequence_length + 1
    if args.model_dir is None:
        generator = torch.Generator().manual_seed(args.seed + client_id)
        starts = torch.randint(64, (32 + 4 * client_id, 1), generator=generator)
        return (starts + torch.arange(block_size) * (client_id + 1)) % 64

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    opener = gzip.open if args.data.suffix == ".gz" else open
    is_jsonl = args.data.name.endswith((".jsonl", ".jsonl.gz", ".json.gz"))
    tokens = []
    with opener(args.data, "rt", encoding="utf-8") as stream:
        lines = (line for line in stream if line.strip())
        for line in islice(lines, args.max_documents):
            text = json.loads(line)[args.text_field] if is_jsonl else line.strip()
            tokens.extend(tokenizer.encode(text, add_special_tokens=False, verbose=False))
            if tokenizer.eos_token_id is not None:
                tokens.append(tokenizer.eos_token_id)

    usable = len(tokens) // block_size * block_size
    blocks = torch.tensor(tokens[:usable], dtype=torch.long).reshape(-1, block_size)
    order = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(args.seed))
    return blocks[order[client_id::args.clients]]
