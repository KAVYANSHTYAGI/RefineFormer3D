"""One call to get the fast version of a model."""
import torch.nn as nn

from .inference_config import InferenceConfig
from .inference_model import InferenceModel


def prepare_for_inference(model: nn.Module, config: InferenceConfig = None, **options) -> InferenceModel:
    """``prepare_for_inference(model, precision="bf16", channels_last=True, fused_kernels=True)``.

    The original ``model`` is modified in place (eval mode, gradients off, kernel flags set); keep a copy if you also
    want to keep training it.
    """
    return InferenceModel(model, config or InferenceConfig(**options))
