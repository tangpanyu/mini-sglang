"""Synchronous, in-process tensor transport for a one-device numerical debugger.

This is NOT a distributed backend. It runs the production EP permutation code,
but snapshots messages in host memory, copies them in rank order, and explicitly
waits for CUDA copies. No NCCL, stream overlap, or network behavior is validated.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch
import torch.distributed as dist
from minisgl.distributed.ep import ExpertParallel
from minisgl.models import glm5_flash


def snapshot(tensor):
    # CPU .clone() also matters: subsequent mutation must not change a message.
    return tensor.detach().to("cpu").clone()


class LocalCollectives:
    def __init__(self, size=4, timeout=60):
        self.size, self.timeout = size, timeout
        self.condition = threading.Condition()
        self.local = threading.local()
        self.pending, self.trace = {}, []
        self.error = None

    def _collect(self, kind, payload, finish):
        rank, step = self.local.rank, self.local.step
        self.local.step += 1
        with self.condition:
            if self.error:
                raise RuntimeError("Another virtual rank failed") from self.error
            slot = self.pending.setdefault(step, {"kind": kind, "ranks": {}})
            if slot["kind"] != kind or rank in slot["ranks"]:
                raise AssertionError("Virtual ranks called different collectives")
            slot["ranks"][rank] = payload
            if len(slot["ranks"]) == self.size:
                values = [slot["ranks"][r] for r in range(self.size)]
                finish(values)
                if any(v[0].is_cuda for v in values):
                    torch.cuda.synchronize()
                slot["done"] = True
                self.condition.notify_all()
            if not self.condition.wait_for(
                lambda: slot.get("done", False) or self.error is not None, self.timeout
            ):
                raise TimeoutError(f"Virtual collective {step} ({kind}) timed out")
            if self.error:
                raise RuntimeError("Another virtual rank failed") from self.error

    def all_to_all_single(
        self, output, tensor, output_split_sizes=None, input_split_sizes=None, group=None
    ):
        sends = list(input_split_sizes or [len(tensor) // self.size] * self.size)
        receives = list(output_split_sizes or [len(output) // self.size] * self.size)
        assert len(sends) == len(receives) == self.size
        assert sum(sends) == len(tensor) and sum(receives) == len(output)

        def finish(values):
            messages = [v[1].split(v[2], dim=0) for v in values]
            for dest, (out, _, _, recv) in enumerate(values):
                assert all(values[src][2][dest] == recv[src] for src in range(self.size))
                result = torch.cat([messages[src][dest] for src in range(self.size)])
                out.copy_(result)
            self.trace.append(
                {
                    "kind": "all_to_all",
                    "inputs": [v[1] for v in values],
                    "sends": [v[2] for v in values],
                    "outputs": [snapshot(v[0]) for v in values],
                }
            )

        self._collect("all_to_all", (output, snapshot(tensor), sends, receives), finish)

    def all_gather(self, outputs, tensor, group=None):
        def finish(values):
            for _, parts, _ in values:
                for r, part in enumerate(parts):
                    part.copy_(values[r][2])
            self.trace.append({"kind": "all_gather", "inputs": [v[2] for v in values]})

        self._collect("all_gather", (tensor, outputs, snapshot(tensor)), finish)

    def reduce(self, tensor, size):
        if size == 1:
            return tensor
        assert size == self.size

        def finish(values):
            # Explicit 0 + 1 + 2 + 3 order, on the original compute device.
            total = values[0][1].to(values[0][0].device).clone()
            for _, message in values[1:]:
                total.add_(message.to(total.device))
            for out, _ in values:
                out.copy_(total)
            self.trace.append(
                {"kind": "all_reduce", "inputs": [v[1] for v in values], "output": snapshot(total)}
            )

        self._collect("all_reduce", (tensor, snapshot(tensor)), finish)
        return tensor

    def run(self, function):
        """function(rank) runs a real module with only its transport replaced."""

        def worker(rank):
            self.local.rank, self.local.step = rank, 0
            try:
                with torch.inference_mode():
                    return function(rank)
            except BaseException as exc:
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()
                raise

        with (
            patch.object(ExpertParallel, "_group", lambda ep, x: None),
            patch.object(dist, "all_to_all_single", self.all_to_all_single),
            patch.object(dist, "all_gather", self.all_gather),
            patch.object(glm5_flash, "reduce", self.reduce),
            ThreadPoolExecutor(max_workers=self.size) as pool,
        ):
            futures = [pool.submit(worker, r) for r in range(self.size)]
            return [f.result() for f in futures]
