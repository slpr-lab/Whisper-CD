import numpy as np
import pytest

import whisper_cd


@pytest.mark.parametrize("options", [{}, {"beam_size": 2}, {"negatives": ["silence"]}])
def test_transcribe_returns_whisper_result(full_vocab_model, audio, options):
    result = whisper_cd.transcribe(
        full_vocab_model, audio, language="en", fp16=False, sample_len=8, **options
    )
    assert set(result) == {"text", "segments", "language"}
    assert isinstance(result["text"], str)
    assert result["language"] == "en"


def test_covers_audio_longer_than_one_window(full_vocab_model, audio):
    result = whisper_cd.transcribe(
        full_vocab_model,
        np.tile(audio, 4),
        language="en",
        fp16=False,
        sample_len=8,
        without_timestamps=True,
        no_speech_threshold=None,
    )
    assert {segment["seek"] for segment in result["segments"]} == {0, 3000}


def test_custom_negative(full_vocab_model, audio):
    calls = []

    class Recorder(whisper_cd.Silence):
        def mel(self, audio, clean_mel, rng):
            calls.append(clean_mel.shape)
            return super().mel(audio, clean_mel, rng)

    whisper_cd.transcribe(
        full_vocab_model, audio, negatives=[Recorder()], language="en", fp16=False, sample_len=4
    )
    assert len(calls) == 1


def test_unknown_negative(full_vocab_model, audio):
    with pytest.raises(ValueError, match="unknown negative"):
        whisper_cd.transcribe(full_vocab_model, audio, negatives=["music"], fp16=False)
