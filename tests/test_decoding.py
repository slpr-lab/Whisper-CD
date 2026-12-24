import math

import pytest
import torch
from whisper.decoding import PyTorchInference

from whisper_cd.decoding import ContrastiveInference, contrastive_logits

PROMPT = torch.tensor([[1, 2, 3]])


def features(model, n):
    generator = torch.Generator().manual_seed(1)
    dims = model.dims
    return [
        torch.randn(1, dims.n_audio_ctx, dims.n_audio_state, generator=generator) for _ in range(n)
    ]


def test_formula_matches_definition():
    clean, negatives = torch.randn(2, 5), torch.randn(3, 2, 5)
    alpha, tau = 0.7, 0.5
    mean_exp = (negatives / tau).softmax(-1).mean(0)
    expected = (1 + alpha * tau) * clean.log_softmax(-1) - alpha * tau * mean_exp.log()
    torch.testing.assert_close(contrastive_logits(clean, negatives, alpha, tau), expected)


def test_single_negative_reduces_to_standard_contrastive_decoding():
    clean, negative = torch.randn(1, 5), torch.randn(1, 5)
    expected = 1.5 * clean.log_softmax(-1) - 0.5 * negative.log_softmax(-1)
    torch.testing.assert_close(contrastive_logits(clean, negative[None], 0.5), expected)


def test_zero_alpha_returns_clean_log_probs(tiny_model):
    clean, *negatives = features(tiny_model, 4)
    contrastive = ContrastiveInference(tiny_model, 3, negatives, alpha=0.0)
    reference = PyTorchInference(tiny_model, 3)
    with torch.no_grad():
        actual = contrastive.logits(PROMPT, clean)
        contrastive.cleanup_caching()
        expected = reference.logits(PROMPT, clean).log_softmax(-1)
    reference.cleanup_caching()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("beam_size", [1, 3])
def test_batched_paths_match_separate_passes(tiny_model, beam_size):
    clean, *negatives = features(tiny_model, 4)
    tokens = PROMPT.repeat(beam_size, 1)
    inference = ContrastiveInference(tiny_model, 3, negatives, alpha=1.0, beam_size=beam_size)
    with torch.no_grad():
        actual = inference.logits(tokens, clean)
        inference.cleanup_caching()
        separate = [tiny_model.decoder(PROMPT, f) for f in [clean, *negatives]]
    expected = contrastive_logits(separate[0], torch.stack(separate[1:]), 1.0)
    torch.testing.assert_close(actual, expected.expand(beam_size, -1, -1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("beam_size", [1, 3])
def test_incremental_decoding_matches_full_pass(tiny_model, beam_size):
    clean, *negatives = features(tiny_model, 4)
    prompt = PROMPT.repeat(beam_size, 1)
    tokens = torch.cat([prompt, torch.arange(4, 4 + beam_size)[:, None]], dim=1)

    incremental = ContrastiveInference(tiny_model, 3, negatives, alpha=1.0, beam_size=beam_size)
    full = ContrastiveInference(tiny_model, 4, negatives, alpha=1.0, beam_size=beam_size)
    with torch.no_grad():
        incremental.logits(prompt, clean)
        assert next(iter(incremental.kv_cache.values())).shape[0] == beam_size + 3
        actual = incremental.logits(tokens, clean)
        incremental.cleanup_caching()
        expected = full.logits(tokens, clean)[:, -1:]
    full.cleanup_caching()
    assert actual.shape == (beam_size, 1, tiny_model.dims.n_vocab)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_rearranging_beams_keeps_negative_paths(tiny_model):
    clean, *negatives = features(tiny_model, 3)
    inference = ContrastiveInference(tiny_model, 3, negatives, alpha=1.0, beam_size=3)
    tokens = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5]])
    with torch.no_grad():
        inference.logits(tokens, clean)
    key = tiny_model.decoder.blocks[0].attn.key
    before = inference.kv_cache[key].clone()
    inference.rearrange_kv_cache([2, 0, 0])
    after = inference.kv_cache[key]
    inference.cleanup_caching()
    torch.testing.assert_close(after, before[[2, 0, 0, 3, 4]])
    assert not inference.kv_cache and not inference.hooks


def test_invalid_arguments(tiny_model):
    with pytest.raises(ValueError, match="at least one"):
        ContrastiveInference(tiny_model, 3, [], alpha=1.0)
    with pytest.raises(ValueError, match="tau"):
        ContrastiveInference(tiny_model, 3, features(tiny_model, 1), alpha=1.0, tau=0.0)


def test_uniform_negatives_do_not_change_ranking():
    clean = torch.randn(1, 8)
    result = contrastive_logits(clean, torch.zeros(3, 1, 8), alpha=1.0)
    torch.testing.assert_close(result, 2 * clean.log_softmax(-1) + math.log(8))
