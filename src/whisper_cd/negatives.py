"""Acoustic perturbations that produce the negative inputs for contrastive decoding."""

from __future__ import annotations

import abc
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from whisper.audio import (
    N_FRAMES,
    N_SAMPLES,
    SAMPLE_RATE,
    load_audio,
    log_mel_spectrogram,
    pad_or_trim,
)


class NegativeStrategy(abc.ABC):
    """Turns a clean recording into the log-Mel spectrogram of a negative input."""

    @abc.abstractmethod
    def mel(self, audio: np.ndarray, clean_mel: Tensor, rng: np.random.RandomState) -> Tensor:
        """Return a negative spectrogram with the same shape as ``clean_mel``.

        Parameters
        ----------
        audio
            Clean 16 kHz mono waveform.
        clean_mel
            Log-Mel spectrogram of ``audio``, including 30 seconds of padding.
        rng
            Seeded random state for strategies that need randomness.
        """


class GaussianNoise(NegativeStrategy):
    """Add Gaussian noise to the waveform at the given signal-to-noise ratio."""

    def __init__(self, snr_db: float = 10.0) -> None:
        self.snr_db = snr_db

    def mel(self, audio: np.ndarray, clean_mel: Tensor, rng: np.random.RandomState) -> Tensor:
        signal_rms = max(np.sqrt(np.mean(audio**2)), 1e-8)
        noise_rms = signal_rms / (10 ** (self.snr_db / 20))
        noise = rng.normal(0, noise_rms, audio.shape)
        noisy = np.clip(audio + noise, -1.0, 1.0).astype(np.float32)
        return log_mel_spectrogram(noisy, clean_mel.shape[0], padding=N_SAMPLES)


class Silence(NegativeStrategy):
    """Replace the spectrogram with zeros."""

    def mel(self, audio: np.ndarray, clean_mel: Tensor, rng: np.random.RandomState) -> Tensor:
        return torch.zeros_like(clean_mel)


class AudioShift(NegativeStrategy):
    """Shift the whole waveform to the left and pad its end with zeros."""

    def __init__(self, shift_seconds: float = 7.0) -> None:
        if shift_seconds < 0:
            raise ValueError(f"shift_seconds must be non-negative, got {shift_seconds}")
        self.shift_seconds = shift_seconds

    def mel(self, audio: np.ndarray, clean_mel: Tensor, rng: np.random.RandomState) -> Tensor:
        # The shift wraps around for recordings shorter than ``shift_seconds``.
        shift = int(self.shift_seconds * SAMPLE_RATE) % len(audio) if len(audio) else 0
        shifted = np.zeros(len(audio), dtype=np.float32)
        shifted[: len(audio) - shift] = audio[shift:]
        return log_mel_spectrogram(shifted, clean_mel.shape[0], padding=N_SAMPLES)


class NegativeMelProvider:
    """Holds the clean and negative spectrograms of one recording and slices segments."""

    def __init__(
        self,
        audio: str | np.ndarray | Tensor,
        strategies: Sequence[NegativeStrategy],
        *,
        n_mels: int = 80,
        seed: int | None = 42,
    ) -> None:
        if not strategies:
            raise ValueError("at least one negative strategy is required")
        if isinstance(audio, str):
            waveform = load_audio(audio)
        elif isinstance(audio, Tensor):
            waveform = audio.cpu().numpy()
        else:
            waveform = audio

        rng = np.random.RandomState(seed)
        clean = log_mel_spectrogram(waveform, n_mels, padding=N_SAMPLES)
        self.content_frames: int = clean.shape[-1] - N_FRAMES
        self._mels = [clean, *(strategy.mel(waveform, clean, rng) for strategy in strategies)]

    def get_segment(
        self, seek: int, size: int, *, device: torch.device | str, dtype: torch.dtype
    ) -> Tensor:
        """Return a ``(1 + K, n_mels, 3000)`` batch whose first row is the clean input."""
        return torch.stack(
            [
                pad_or_trim(mel[:, seek : seek + size], N_FRAMES).to(device).to(dtype)
                for mel in self._mels
            ]
        )
