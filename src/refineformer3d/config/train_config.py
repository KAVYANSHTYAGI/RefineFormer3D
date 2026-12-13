"""Training-loop settings."""
from dataclasses import dataclass


@dataclass
class TrainConfig:
    epochs: int = 300
    amp: str = "fp16"                # "fp16" | "bf16" | "none"  (ignored on CPU)
    grad_clip: float = 0.0           # 0 disables gradient clipping
    ema_decay: float = 0.0           # weight EMA used for validation and best.pt (0 = off; e.g. 0.999)
    resume: bool = True              # continue from <output_dir>/last.pt when present
    device: str = "cuda"
    seed: int = 42
    output_dir: str = "runs/refineformer3d_brats"
