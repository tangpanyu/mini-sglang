"""Metadata only: GLM layers dispatch KDA/DSA with explicit hybrid storage."""

from dataclasses import dataclass

import torch

from .base import BaseAttnBackend, BaseAttnMetadata


@dataclass
class GlmMetadata(BaseAttnMetadata):
    last_indices: torch.Tensor

    def get_last_indices(self, bs):
        return self.last_indices[:bs]


class GlmBackend(BaseAttnBackend):
    def prepare_metadata(self, batch):
        device = batch.out_loc.device
        lengths = [r.extend_len for r in batch.reqs]
        batch.attn_metadata = GlmMetadata(
            positions=torch.cat(
                [torch.arange(r.cached_len, r.device_len, device=device) for r in batch.reqs]
            ),
            last_indices=torch.tensor(lengths, device=device).cumsum(0) - 1,
        )

    def forward(self, *args, **kwargs):
        raise RuntimeError("GLM attention is dispatched by its layer type")

    def init_capture_graph(self, *args, **kwargs):
        raise ValueError("GLM currently requires eager execution")

    prepare_for_capture = init_capture_graph
    prepare_for_replay = init_capture_graph
