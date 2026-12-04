"""looped-Qwen3.8-Qwen4: LoopUS post-training & native SGLang inference for Qwen3.5 / Qwen3.8 FP8 models."""
from .fp8_linear import FP8BlockLinear, load_qwen35_text_fp8
from .loopus_model import LoopUSConfig, LoopUSQwen35, SelectiveGate

__all__ = [
    "FP8BlockLinear",
    "LoopUSConfig",
    "LoopUSQwen35",
    "SelectiveGate",
    "load_qwen35_text_fp8",
]
