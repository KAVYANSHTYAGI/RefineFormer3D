"""Top-level experiment configuration."""
from dataclasses import dataclass, field

from .augment_config import AugmentConfig
from .data_config import DataConfig
from .loss_config import LossConfig
from .model_config import ModelConfig
from .optim_config import OptimConfig
from .train_config import TrainConfig


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
