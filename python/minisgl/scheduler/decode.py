from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set

from minisgl.core import Batch, Req


@dataclass
class DecodeManager:
    running_reqs: Set[Req] = field(default_factory=set)

    def add_reqs(self, reqs: Iterable[Req]) -> None:
        self.running_reqs.update(req for req in reqs if req.can_decode())

    def remove_req(self, req: Req) -> None:
        self.running_reqs.discard(req)

    @property
    def inflight_tokens(self) -> int:
        return sum(req.remain_len for req in self.running_reqs)

    def schedule_next_batch(self) -> Batch | None:
        if not self.runnable:
            return None
        # Object-address order differs across TP processes. Collectives require
        # every rank to pack requests in exactly the same order.
        reqs = sorted(
            (req for req in self.running_reqs if req.can_decode()), key=lambda req: req.uid
        )
        return Batch(reqs=reqs, phase="decode") if reqs else None

    @property
    def runnable(self) -> bool:
        return bool(self.running_reqs)
