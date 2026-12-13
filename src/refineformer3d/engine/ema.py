"""Exponential moving average of model weights."""
import copy
from typing import Any, Dict

import torch
import torch.nn as nn


class ModelEMA:
    """Keeps ``ema.module``, a copy of the model whose weights are an exponential moving average of the training weights.

    The averaged model is usually a little better and much less noisy than the raw weights, so it is the one
    evaluated and saved as ``best.pt``. The decay ramps up during the first steps (``min(decay, (1 + n) / (10 + n))``),
    and buffers (e.g. BatchNorm statistics) are copied, not averaged.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state, model_state = self.module.state_dict(), model.state_dict()
        param_names = {name for name, _ in model.named_parameters()}
        for key, value in ema_state.items():
            if key in param_names and value.dtype.is_floating_point:
                value.mul_(d).add_(model_state[key].detach(), alpha=1.0 - d)
            else:
                value.copy_(model_state[key])

    def state_dict(self) -> Dict[str, Any]:
        return {"ema_state": self.module.state_dict(), "ema_updates": self.updates}

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        self.module.load_state_dict(payload["ema_state"])
        self.updates = int(payload["ema_updates"])
