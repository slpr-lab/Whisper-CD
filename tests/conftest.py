import numpy as np
import pytest
import torch
from whisper import Whisper
from whisper.audio import SAMPLE_RATE
from whisper.model import ModelDimensions


def make_model(n_audio_ctx: int, n_vocab: int, n_text_ctx: int) -> Whisper:
    torch.manual_seed(0)
    model = Whisper(
        ModelDimensions(
            n_mels=80,
            n_audio_ctx=n_audio_ctx,
            n_audio_state=64,
            n_audio_head=4,
            n_audio_layer=2,
            n_vocab=n_vocab,
            n_text_ctx=n_text_ctx,
            n_text_state=64,
            n_text_head=4,
            n_text_layer=2,
        )
    )
    # Whisper leaves this parameter uninitialized until a checkpoint is loaded.
    torch.nn.init.normal_(model.decoder.positional_embedding, std=0.02)
    return model.eval()


@pytest.fixture
def tiny_model() -> Whisper:
    """Random model with a small vocabulary, for logit-level tests."""
    return make_model(n_audio_ctx=100, n_vocab=100, n_text_ctx=50)


@pytest.fixture
def full_vocab_model() -> Whisper:
    """Random model that is compatible with Whisper's tokenizer and audio pipeline."""
    return make_model(n_audio_ctx=1500, n_vocab=51865, n_text_ctx=448)


@pytest.fixture
def audio() -> np.ndarray:
    """Ten seconds of quiet noise at 16 kHz."""
    return np.random.RandomState(42).randn(10 * SAMPLE_RATE).astype(np.float32) * 0.1
