"""Replicated TP activations -> variable all-to-all experts -> replicated activations.

This intentionally supports only EP=1 or EP=world (no expert-internal TP).
Each route sends one activation; counts synchronize with the host. No DeepEP,
CUDA graph capture, communication overlap, or quantized transport is implied.
"""

from datetime import timedelta

import torch
import torch.distributed as dist


class ExpertParallel:
    def __init__(self, rank: int, size: int, timeout: float = 60.0):
        if not 0 <= rank < size or timeout <= 0:
            raise ValueError("Invalid EP rank, size or timeout")
        self.rank, self.size, self.timeout = rank, size, timeout
        self.group = None
        self.device_type = None

    def _group(self, x):
        if not dist.is_initialized():
            raise RuntimeError("EP requires an initialized process group")
        if dist.get_rank() != self.rank or dist.get_world_size() != self.size:
            raise RuntimeError("EP must cover the whole Mini TP world")
        if self.group is None:
            # The TP default group may be CPU Gloo when PyNCCL is enabled.
            # All layers share this object; create exactly one EP data group.
            self.group = dist.new_group(
                ranks=list(range(self.size)),
                backend="nccl" if x.is_cuda else "gloo",
                timeout=timedelta(seconds=self.timeout),
            )
            self.device_type = x.device.type
        if x.device.type != self.device_type:
            raise RuntimeError("Cannot move an initialized EP model between CPU and CUDA")
        return self.group

    def forward(self, x, indices, weights, local_experts, compute):
        """compute receives [routes,H] and local expert ids [routes,1].

        Input tokens/routing are replicated across ranks. Return order is the
        original token order on every rank. No state survives this invocation
        except the shared process group (released with the engine's groups).
        """
        group = self._group(x)
        tokens, hidden = x.shape
        if tokens == 0:
            return x.new_empty((0, hidden))
        begin, end = tokens * self.rank // self.size, tokens * (self.rank + 1) // self.size
        choices = indices.shape[1]
        ids = indices[begin:end].reshape(-1)
        destinations = ids // local_experts
        order = destinations.argsort(stable=True)
        send_counts = torch.bincount(destinations, minlength=self.size).to(torch.int64)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=group)
        sends, receives = send_counts.tolist(), recv_counts.tolist()

        def exchange(tensor, out_counts, in_counts):
            output = tensor.new_empty((sum(out_counts), *tensor.shape[1:]))
            dist.all_to_all_single(output, tensor.contiguous(), out_counts, in_counts, group=group)
            return output

        # A route's position in `order` is also its return address; reversing
        # splits restores that order, so no token ids need to cross the link.
        dispatched = exchange(x[begin + order // choices], receives, sends)
        expert_ids = exchange((ids[order] % local_experts)[:, None], receives, sends)
        if len(dispatched):
            result = compute(dispatched, expert_ids).float()
        else:
            # Still participate in reverse exchange when this rank has no work.
            result = x.new_empty((0, hidden), dtype=torch.float32)
        returned = exchange(result, sends, receives)
        restored = torch.empty_like(returned)
        restored[order] = returned
        local = (
            (restored.reshape(end - begin, choices, hidden) * weights[begin:end, :, None].float())
            .sum(1)
            .to(x.dtype)
        )

        # Restore the replicated layout expected by shared experts/mHC/attention.
        # Equal-size padding also handles T < EP and uneven token partitions.
        rows = (tokens + self.size - 1) // self.size
        padded = x.new_zeros((rows, hidden))
        padded[: end - begin] = local
        parts = [torch.empty_like(padded) for _ in range(self.size)]
        dist.all_gather(parts, padded, group=group)
        return torch.cat(
            [
                part[: tokens * (r + 1) // self.size - tokens * r // self.size]
                for r, part in enumerate(parts)
            ],
            dim=0,
        )
