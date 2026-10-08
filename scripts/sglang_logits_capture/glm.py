"""Export the original SGLang logits; never replace model computation or weights."""

import json
import os
from pathlib import Path

import torch
from glm_artifact import runtime_identity
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration as OriginalModel


class Glm5NextForConditionalGeneration(OriginalModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        original = self.logits_processor._get_logits
        self._capture_number = 0

        def capture(hidden_states, lm_head, logits_metadata, *args, **kwargs):
            logits = original(hidden_states, lm_head, logits_metadata, *args, **kwargs)
            control = Path(os.environ["MINISGL_SGLANG_CAPTURE_CONTROL"])
            if (
                torch.distributed.get_rank() == 0
                and logits_metadata.forward_mode.is_extend()
                and logits_metadata.extend_return_logprob
                and control.is_file()
            ):
                destination = Path(json.loads(control.read_text())["directory"])
                destination.mkdir(parents=True, exist_ok=True)
                runtime_path = destination / "runtime.json"
                if not runtime_path.exists():
                    runtime_path.write_text(json.dumps(runtime_identity(torch), indent=2) + "\n")
                # _get_logits has already gathered TP vocab shards and applied
                # any configured scale/softcap. Copy before buffers are reused.
                torch.save(
                    logits.detach().float().cpu().clone(),
                    destination / f"{self._capture_number:06d}.pt",
                )
                self._capture_number += 1
            return logits

        self.logits_processor._get_logits = capture
        self._layer_capture_numbers = {}

        def capture_layer(module, arguments, keywords, output, *, layer_index):
            control = Path(os.environ["MINISGL_SGLANG_CAPTURE_CONTROL"])
            if torch.distributed.get_rank() != 0 or not control.is_file():
                return
            settings = json.loads(control.read_text())
            if not settings.get("trace_layers"):
                return
            batch = keywords.get("forward_batch")
            if batch is None:
                batch = arguments[2]
            if not batch.forward_mode.is_extend():
                return
            hidden, residual = output[:2]
            destination = Path(settings["directory"]) / "layers"
            destination.mkdir(parents=True, exist_ok=True)
            number = self._layer_capture_numbers.get(layer_index, 0)
            torch.save(
                {
                    "hidden_states": hidden.detach().cpu().clone(),
                    "residual": residual.detach().cpu().clone() if residual is not None else None,
                    "forward_mode": str(batch.forward_mode),
                },
                destination / f"layer-{layer_index:02d}-{number:06d}.pt",
            )
            self._layer_capture_numbers[layer_index] = number + 1

        from functools import partial

        for layer_index, layer in enumerate(self.model.layers):
            layer.register_forward_hook(
                partial(capture_layer, layer_index=layer_index), with_kwargs=True
            )


EntryClass = Glm5NextForConditionalGeneration
