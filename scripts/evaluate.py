"""Evaluate Whisper and Whisper-CD on a long-form benchmark.

Examples
--------
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD
uv run scripts/evaluate.py --data-dir data/coraal --regions VLD --method baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import whisper

import whisper_cd
from whisper_cd.evaluation import (
    corpus_wer,
    detect_dataset_type,
    find_recordings,
    load_reference,
    normalize,
    normalize_coraal,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Whisper-CD on a long-form benchmark.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--regions", nargs="+", help="CORAAL regions to evaluate, e.g. VLD")
    parser.add_argument("--files", nargs="+", help="file stems to evaluate (default: all)")

    parser.add_argument("--model", default="turbo", help="Whisper model, e.g. turbo or large-v3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--method", choices=["cd", "baseline"], default="cd")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-context", action="store_true", help="do not pass previous text")

    group = parser.add_argument_group("contrastive decoding")
    group.add_argument("--alpha", type=float, default=1.0, help="contrastive strength")
    group.add_argument("--tau", type=float, default=1.0, help="aggregation temperature")
    group.add_argument(
        "--negatives",
        nargs="+",
        choices=["silence", "gaussian", "shift"],
        default=["silence", "gaussian", "shift"],
    )
    group.add_argument("--snr-db", type=float, default=10.0)
    group.add_argument("--shift-seconds", type=float, default=7.0)
    group.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    is_coraal = detect_dataset_type(args.data_dir) == "coraal"
    normalizer = normalize_coraal if is_coraal else normalize
    recordings = find_recordings(args.data_dir, regions=args.regions, files=args.files)
    if not recordings:
        raise SystemExit("no matching recordings found")

    model = whisper.load_model(args.model, device=args.device)
    options = {
        "language": "en",
        "temperature": 0.0,
        "beam_size": args.beam_size,
        "condition_on_previous_text": not args.no_context,
        "fp16": torch.device(args.device).type != "cpu",
    }
    if args.method == "cd":
        options |= {
            "alpha": args.alpha,
            "tau": args.tau,
            "negatives": args.negatives,
            "snr_db": args.snr_db,
            "shift_seconds": args.shift_seconds,
            "seed": args.seed,
        }

    rows = []
    for i, (audio, transcript) in enumerate(recordings, start=1):
        reference = load_reference(transcript)
        if not normalizer(reference):
            logging.warning("skipping %s: empty reference", audio.name)
            continue
        duration = len(whisper.load_audio(str(audio))) / whisper.audio.SAMPLE_RATE
        transcribe = whisper_cd.transcribe if args.method == "cd" else whisper.transcribe
        start = time.perf_counter()
        result = transcribe(model, str(audio), **options)
        elapsed = time.perf_counter() - start

        n_tokens = sum(len(segment["tokens"]) for segment in result["segments"])
        row = {
            "file": audio.name,
            "wer": corpus_wer([reference], [result["text"]], normalizer),
            "duration": duration,
            "elapsed": elapsed,
            "tokens": n_tokens,
            "reference": reference,
            "hypothesis": result["text"],
        }
        rows.append(row)
        logging.info("[%d/%d] %s  WER %.2f%%", i, len(recordings), audio.name, 100 * row["wer"])

    if not rows:
        raise SystemExit("no recordings were scored")

    elapsed = sum(row["elapsed"] for row in rows)
    summary = {
        "wer": corpus_wer(
            [row["reference"] for row in rows], [row["hypothesis"] for row in rows], normalizer
        ),
        "rtf": elapsed / sum(row["duration"] for row in rows),
        "tokens_per_second": sum(row["tokens"] for row in rows) / elapsed,
        "files": len(rows),
    }
    config = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}

    name = f"{args.data_dir.resolve().name}_{args.model.replace('/', '_')}_{args.method}"
    if args.method == "cd":
        name += f"_a{args.alpha}_{'-'.join(args.negatives)}"
    name += f"_beam{args.beam_size}" + ("_noctx" if args.no_context else "")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{name}.json"
    output.write_text(
        json.dumps({"summary": summary, "config": config, "files": rows}, indent=2),
        encoding="utf-8",
    )
    logging.info(
        "WER %.2f%%  RTF %.4f  %.1f tokens/s  (%d files)\nSaved to %s",
        100 * summary["wer"],
        summary["rtf"],
        summary["tokens_per_second"],
        summary["files"],
        output,
    )


if __name__ == "__main__":
    main()
