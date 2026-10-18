"""The reference oracle must ignore invalid cache slots, including NaNs."""

import pytest
import torch
from minisgl.layers.glm_ops import sparse_attention


@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -float("inf")])
def test_invalid_locations_cannot_contaminate_attention(poison):
    latent = torch.tensor([[poison, poison, poison], [1.0, 2.0, 3.0], [-2.0, 4.0, 1.0]])
    query = torch.tensor([[[0.5, -0.25, 1.0]], [[1.0, 1.0, 1.0]]])
    locations = torch.tensor([[1, -1, 2], [-1, -1, -1]])
    actual = sparse_attention(query, latent, locations, 0.5)
    valid = latent[1:]
    expected = (query[0] @ valid.T * 0.5).softmax(-1) @ valid
    torch.testing.assert_close(actual[0], expected)
    assert torch.equal(actual[1], torch.zeros_like(actual[1]))
    assert torch.isfinite(actual).all()
