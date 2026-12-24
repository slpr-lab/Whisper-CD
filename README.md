# Whisper-CD

**Accurate Long-Form Speech Recognition using Multi-Negative Contrastive Decoding**

Hoseong Ahn, Jeongyun Chae, Yoonji Park, Kyuhong Shim (Sungkyunkwan University)

[![arXiv](https://img.shields.io/badge/arXiv-2603.06193-B31B1B)](https://arxiv.org/abs/2603.06193)
[![Interspeech 2026](https://img.shields.io/badge/Interspeech-2026-2F80ED)](https://doi.org/10.21437/Interspeech.2026-3058)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

Whisper-CD reduces hallucinations, repetition loops and omissions in long-form transcription without any training. At each decoding step, it contrasts the logits of the clean audio against those of three perturbed inputs (Gaussian noise, silence and a temporal shift), combined with a log-mean-exp. It works with the original Whisper checkpoints.

![Overview of Whisper-CD](assets/overview.png)

## Installation

Install [uv](https://docs.astral.sh/uv/) and FFmpeg (e.g. `apt install ffmpeg`), then:

```bash
git clone https://github.com/slpr-lab/Whisper-CD.git
cd Whisper-CD
uv sync --extra eval
```

## Usage

`whisper_cd.transcribe` takes a model loaded with `whisper.load_model` and returns the same dictionary as `whisper.transcribe`.

```python
import whisper
import whisper_cd

model = whisper.load_model("turbo")
result = whisper_cd.transcribe(model, "audio.mp3", language="en")
print(result["text"])
```

| Argument | Default | Description |
|---|---|---|
| `alpha` | `1.0` | Contrastive strength |
| `tau` | `1.0` | Temperature of the log-mean-exp over the negatives |
| `negatives` | `("silence", "gaussian", "shift")` | Negative inputs to contrast against |
| `snr_db` | `10.0` | SNR of the Gaussian noise negative, in dB |
| `shift_seconds` | `7.0` | Leftward shift of the temporal shift negative, in seconds |

The other arguments follow `whisper.transcribe`. Temperature fallback is off by default, as in the paper; pass `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` to enable it.

To use your own perturbation, subclass `whisper_cd.NegativeStrategy` and pass an instance in `negatives`.

## Results

Results reported in the paper:

![Table 1 of the paper: WER and throughput of Whisper and Whisper-CD](assets/results.png)

## Evaluation

```bash
# Whisper-CD
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD --model turbo --alpha 1.0

# Whisper baseline
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD --model turbo --method baseline

# Whisper baseline with beam search
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD --model turbo --method baseline --beam-size 5

# A single negative
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD --model turbo --negatives silence
```

The script prints the corpus-level WER and saves the transcripts to `results/`. `--data-dir` accepts the directory layout of [CORAAL](https://oraal.uoregon.edu/coraal) (`{region}/audio`, `{region}/transcripts`) or [Earnings22](https://github.com/revdotcom/speech-datasets/tree/main/earnings22) (`media`, `transcripts/nlp_references`).

## Citation

```bibtex
@inproceedings{ahn26b_interspeech,
  title     = {{Whisper-CD: Accurate Long-Form Speech Recognition using Multi-Negative Contrastive Decoding}},
  author    = {Hoseong Ahn and Jeongyun Chae and Yoonji Park and Kyuhong Shim},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {804--808},
  doi       = {10.21437/Interspeech.2026-3058},
  issn      = {2958-1796},
}
```

## Acknowledgements

This project builds on [OpenAI Whisper](https://github.com/openai/whisper). The transcription loop is adapted from its source code, and both projects are released under the MIT License.
