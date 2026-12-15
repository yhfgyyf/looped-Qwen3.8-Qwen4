"""LoopUS Recurrent-Depth Latent Reasoning for Qwen4-35B-A3B-FP8 (CPU N-gram + FP8 MoE + 4-stream mHC)."""
from .fast_kernels import apply_fast_qwen4_kernels
from .fp8_cpu_ngram import CPUFP8NGramEmbedding, FP8MoEExperts, load_qwen4_text_fp8_cpu_ngram
from .loopus_model import LoopUSQwen4, Qwen4LoopUSConfig

__all__ = [
    "apply_fast_qwen4_kernels",
    "CPUFP8NGramEmbedding",
    "FP8MoEExperts",
    "load_qwen4_text_fp8_cpu_ngram",
    "LoopUSQwen4",
    "Qwen4LoopUSConfig",
]
