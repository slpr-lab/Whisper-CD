"""Whisper-CD: multi-negative contrastive decoding for long-form speech recognition."""

from .negatives import (
    AudioShift,
    GaussianNoise,
    NegativeMelProvider,
    NegativeStrategy,
    Silence,
)
from .transcribe import transcribe

__version__ = "0.1.0"

__all__ = [
    "AudioShift",
    "GaussianNoise",
    "NegativeMelProvider",
    "NegativeStrategy",
    "Silence",
    "transcribe",
]
