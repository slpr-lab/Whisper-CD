import numpy as np
import pytest
import torch
from whisper.audio import N_FRAMES, N_SAMPLES, SAMPLE_RATE, log_mel_spectrogram

from whisper_cd import AudioShift, GaussianNoise, NegativeMelProvider, Silence


def test_segment_shape_and_order(audio):
    provider = NegativeMelProvider(audio, [Silence(), GaussianNoise(), AudioShift()])
    segment = provider.get_segment(0, 1000, device="cpu", dtype=torch.float32)

    assert provider.content_frames == 1000
    assert segment.shape == (4, 80, N_FRAMES)
    clean = log_mel_spectrogram(audio, 80, padding=N_SAMPLES)
    torch.testing.assert_close(segment[0, :, :1000], clean[:, :1000])
    assert segment[1].count_nonzero() == 0
    assert not torch.allclose(segment[2], segment[0])
    assert not torch.allclose(segment[3], segment[0])


def test_gaussian_noise_is_seeded(audio):
    def segment(seed):
        provider = NegativeMelProvider(audio, [GaussianNoise()], seed=seed)
        return provider.get_segment(0, 1000, device="cpu", dtype=torch.float32)

    torch.testing.assert_close(segment(1), segment(1))
    assert not torch.allclose(segment(1)[1], segment(2)[1])


def test_audio_shift_moves_audio_left(audio):
    clean = log_mel_spectrogram(audio, 80, padding=N_SAMPLES)
    shifted = AudioShift(7.0).mel(audio, clean, np.random.RandomState(0))

    expected = np.concatenate([audio[7 * SAMPLE_RATE :], np.zeros(7 * SAMPLE_RATE)])
    expected_mel = log_mel_spectrogram(expected.astype(np.float32), 80, padding=N_SAMPLES)
    torch.testing.assert_close(shifted, expected_mel)


def test_invalid_arguments(audio):
    with pytest.raises(ValueError, match="at least one"):
        NegativeMelProvider(audio, [])
    with pytest.raises(ValueError, match="non-negative"):
        AudioShift(-1.0)
