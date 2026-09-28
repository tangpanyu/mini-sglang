import json

import pytest
import torch
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_weight import load_glm_weights, save_glm_fixture
from safetensors.torch import load_file, save_file

from .helpers import small_config


@pytest.mark.parametrize("damage", ["shape", "dtype", "downcast", "duplicate", "index", "missing"])
def test_reject_before_allocation(tmp_path, damage):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Glm5FlashForCausalLM(small_config()).initialize_dummy("cpu")
        save_glm_fixture(model, tmp_path)
        file = tmp_path / "model.safetensors"
        weights = load_file(file)
        name = "lm_head.weight"
        if damage == "shape":
            weights[name] = weights[name][:-1]
        elif damage == "dtype":
            weights[name] = weights[name].half()
        elif damage == "downcast":
            weights[name] = weights[name].float()
        elif damage == "duplicate":
            save_file({name: weights[name]}, tmp_path / "duplicate.safetensors")
        elif damage == "index":
            index = dict.fromkeys(weights, file.name)
            index[name] = "absent.safetensors"
            (tmp_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": index})
            )
        else:
            del weights[name]
        save_file(weights, file)
        with torch.device("meta"):
            target = Glm5FlashForCausalLM(small_config())
        with pytest.raises(ValueError):
            load_glm_weights(target, tmp_path, "cpu")
        assert all(p.is_meta for p in target.parameters())
    finally:
        torch.set_default_dtype(previous)
