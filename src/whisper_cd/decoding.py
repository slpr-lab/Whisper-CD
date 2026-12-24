"""Batched multi-negative contrastive decoding on top of Whisper's decoding task."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from whisper import DecodingOptions, Whisper
from whisper.decoding import BeamSearchDecoder, DecodingTask, Inference


def contrastive_logits(clean: Tensor, negatives: Tensor, alpha: float, tau: float = 1.0) -> Tensor:
    """Contrast clean logits against the log-mean-exp of ``K`` negative logits.

    Computes ``(1 + alpha * tau) * clean - alpha * tau * log(mean_k(exp(neg_k / tau)))``
    after normalizing the logits with a log-softmax.

    Parameters
    ----------
    clean
        Logits of the clean input, shape ``(..., vocab)``.
    negatives
        Logits of the negative inputs, shape ``(K, ..., vocab)``.
    alpha
        Contrastive strength. Zero returns the clean log-probabilities.
    tau
        Aggregation temperature. Smaller values focus on the dominant negative.
    """
    log_probs = F.log_softmax(negatives / tau, dim=-1)
    mixture = torch.logsumexp(log_probs, dim=0) - math.log(negatives.shape[0])
    weight = alpha * tau
    return (1.0 + weight) * F.log_softmax(clean, dim=-1) - weight * mixture


class ContrastiveInference(Inference):
    """Decodes the clean and negative paths in one decoder pass per step.

    All paths share the same token prefix and are packed along the batch dimension.
    With several beams, the negative paths follow only the first beam of each audio and
    their logits are shared by all beams, so the batch size is ``beams + K`` per audio.
    """

    def __init__(
        self,
        model: Whisper,
        initial_token_length: int,
        negative_features: Sequence[Tensor],
        *,
        alpha: float,
        tau: float = 1.0,
        beam_size: int = 1,
    ) -> None:
        if not negative_features:
            raise ValueError("at least one negative input is required")
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")
        self.model = model
        self.initial_token_length = initial_token_length
        self.negative_features = list(negative_features)
        self.alpha = alpha
        self.tau = tau
        self.beam_size = beam_size
        self.kv_cache: dict[Any, Tensor] = {}
        self.hooks: list[Any] = []

    def logits(self, tokens: Tensor, audio_features: Tensor) -> Tensor:
        if not self.kv_cache:
            self.kv_cache, self.hooks = self.model.install_kv_cache_hooks()

        if tokens.shape[-1] > self.initial_token_length:
            # only need to use the last token except in the first forward pass
            tokens = tokens[:, -1:]

        n_batch = tokens.shape[0]
        n_audio = n_batch // self.beam_size
        n_negatives = len(self.negative_features)

        negative_tokens = tokens[:: self.beam_size].repeat(n_negatives, 1)
        if audio_features.shape[0] == 1:
            clean_features = audio_features.expand(n_batch, -1, -1)
        else:
            clean_features = audio_features.repeat_interleave(self.beam_size, dim=0)
        features = [clean_features, *(f.expand(n_audio, -1, -1) for f in self.negative_features)]

        logits = self.model.decoder(
            torch.cat([tokens, negative_tokens]), torch.cat(features), kv_cache=self.kv_cache
        )

        clean = logits[:n_batch]
        negatives = logits[n_batch:].unflatten(0, (n_negatives, n_audio))
        negatives = negatives.repeat_interleave(self.beam_size, dim=1)
        contrasted = contrastive_logits(clean, negatives, self.alpha, self.tau)

        if torch.isnan(contrasted).any():
            warnings.warn("NaN in contrastive logits; replacing with -inf", stacklevel=2)
        return torch.nan_to_num(contrasted, nan=-float("inf"))

    def cleanup_caching(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.kv_cache = {}
        self.hooks = []

    def rearrange_kv_cache(self, source_indices: list[int]) -> None:
        n_clean = len(source_indices)
        if source_indices == list(range(n_clean)):
            return
        # Reorder the clean beams and leave the negative paths in place.
        n_total = n_clean + len(self.negative_features) * (n_clean // self.beam_size)
        indices = list(source_indices) + list(range(n_clean, n_total))
        for module, cache in self.kv_cache.items():
            self.kv_cache[module] = cache[indices].detach()


class ContrastiveDecodingTask(DecodingTask):
    """Whisper decoding task that applies multi-negative contrastive decoding."""

    def __init__(
        self,
        model: Whisper,
        options: DecodingOptions,
        negative_features: Sequence[Tensor],
        *,
        alpha: float,
        tau: float = 1.0,
    ) -> None:
        super().__init__(model, options)
        self.inference = ContrastiveInference(
            model,
            len(self.initial_tokens),
            negative_features,
            alpha=alpha,
            tau=tau,
            beam_size=self.n_group,
        )
        if isinstance(self.decoder, BeamSearchDecoder):
            self.decoder.inference = self.inference
