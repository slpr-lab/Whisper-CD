"""Dataset loading, text normalization and WER for the long-form benchmarks."""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from whisper.normalizers import EnglishTextNormalizer

logger = logging.getLogger(__name__)

_whisper_normalizer = EnglishTextNormalizer()

PARALINGUISTIC_TAGS = {
    "laugh", "laughing", "laughter", "pause", "pausing", "breath", "breathing", "exhale",
    "inhale", "cough", "coughing", "noise", "sound", "sound effect", "overlapping", "overlap",
    "unclear", "inaudible", "unintelligible", "ts", "mm", "mmhm", "mhm", "uh", "um", "er",
    "ah", "hm",
}  # fmt: skip

COMMON_FIXES = {"ninteen": "nineteen"}


# --- Normalization -----------------------------------------------------------------------


def _is_redaction_tag(content: str) -> bool:
    content = content.strip()
    if content.startswith(("RD-", "REDACTED")) or "unintelligible" in content.lower():
        return True
    return content.isupper() and content.replace("-", "").replace("_", "").isalpha()


def _is_paralinguistic_tag(content: str) -> bool:
    words = re.findall(r"[a-z]+", content.strip().lower())
    return bool(words) and all(word in PARALINGUISTIC_TAGS for word in words)


def _process_slashes(text: str) -> str:
    """Drop redaction tags such as ``/RD-NAME-1/`` and unwrap other slashed text."""
    return re.sub(r"/([^/]+)/", lambda m: " " if _is_redaction_tag(m[1]) else m[1], text)


def _process_brackets(text: str) -> str:
    """Drop bracketed paralinguistic tags and unwrap other bracketed text."""

    def replace(match: re.Match[str]) -> str:
        return " " if _is_paralinguistic_tag(match[1]) else f" {match[1]} "

    def replace_square(match: re.Match[str]) -> str:
        content = match[1].strip()
        is_tag = _is_paralinguistic_tag(content) and len(re.findall(r"[a-zA-Z]+", content)) <= 3
        return " " if is_tag else f" {content} "

    text = re.sub(r"<([^>]+)>", replace, text)
    text = re.sub(r"\(([^)]+)\)", replace, text)
    text = re.sub(r"\[([^\]]+)\]", replace_square, text)
    return text.replace("[", " ").replace("]", " ")


def _remove_stutters(text: str) -> str:
    """Remove cut-off words, e.g. ``"bor- born"`` becomes ``"born"``."""
    words = text.split()
    kept = []
    for i, word in enumerate(words):
        if word.endswith("-") and len(word) > 1:
            fragment = word[:-1]
            following = words[i + 1].lower() if i + 1 < len(words) else ""
            if len(fragment) <= 2 or following.startswith(fragment.lower()):
                continue
        kept.append(word)
    return " ".join(kept)


def normalize(text: str) -> str:
    """Apply Whisper's English text normalizer."""
    text = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"\s+", " ", _whisper_normalizer(text)).strip() if text else ""


def normalize_coraal(text: str) -> str:
    """Resolve CORAAL annotations, then apply Whisper's English text normalizer."""
    text = _process_brackets(_process_slashes(re.sub(r"\s+", " ", text.strip())))
    text = _remove_stutters(text)
    text = re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", text)
    return normalize(" ".join(COMMON_FIXES.get(word.lower(), word) for word in text.split()))


# --- Datasets ----------------------------------------------------------------------------


def _load_coraal_transcript(path: Path) -> str:
    utterances = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            content = (row.get("Content") or "").strip()
            if not content or content.startswith("("):
                continue
            content = re.sub(r"/RD-[^/]+/", "", content).strip()
            if len(content) > 1:
                utterances.append(content)
    return " ".join(utterances)


def _load_nlp_transcript(path: Path) -> str:
    """Rebuild text from a pipe-separated ``.nlp`` file of the Rev datasets."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return ""
    has_prepunctuation = "prepunctuation" in lines[0].strip().split("|")
    tokens = []
    for line in lines[1:]:
        fields = line.strip().split("|")
        if len(fields) < 5:
            continue
        prefix = fields[5] if has_prepunctuation and len(fields) > 5 else ""
        tokens.append(prefix + fields[0] + fields[4])
    return " ".join(tokens)


def load_reference(path: Path) -> str:
    """Read the reference text of a CORAAL ``.txt`` or Rev ``.nlp`` transcript."""
    return _load_nlp_transcript(path) if path.suffix == ".nlp" else _load_coraal_transcript(path)


def detect_dataset_type(data_dir: Path) -> str:
    """Return ``"nlp"`` or ``"coraal"`` depending on the directory layout."""
    if (data_dir / "media").is_dir() and (data_dir / "transcripts" / "nlp_references").is_dir():
        return "nlp"
    for region in data_dir.iterdir():
        if region.name.startswith((".", "_")):
            continue
        if (region / "audio").is_dir() and (region / "transcripts").is_dir():
            return "coraal"
    raise ValueError(
        f"unrecognized dataset layout in {data_dir}: expected {{region}}/audio and "
        "{region}/transcripts (CORAAL), or media and transcripts/nlp_references"
    )


def find_recordings(
    data_dir: Path,
    *,
    regions: Iterable[str] | None = None,
    files: Iterable[str] | None = None,
) -> list[tuple[Path, Path]]:
    """List ``(audio, transcript)`` pairs, optionally restricted by region or file stem."""
    pairs: list[tuple[Path, Path]] = []
    if detect_dataset_type(data_dir) == "nlp":
        references = {
            p.stem: p for p in (data_dir / "transcripts" / "nlp_references").glob("*.nlp")
        }
        for audio in (data_dir / "media").iterdir():
            if audio.is_file() and audio.stem in references:
                pairs.append((audio, references[audio.stem]))
            elif audio.is_file() and not audio.name.startswith("."):
                logger.warning("no transcript for %s", audio.name)
    else:
        selected = {region.upper() for region in regions} if regions is not None else None
        for transcript in data_dir.glob("*/transcripts/*.txt"):
            region = transcript.parent.parent
            if region.name.startswith((".", "_")) or transcript.name.startswith("._"):
                continue
            if "metadata" in transcript.name.lower():
                continue
            if selected is not None and region.name.upper() not in selected:
                continue
            audio = region / "audio" / f"{transcript.stem}.wav"
            if audio.exists():
                pairs.append((audio, transcript))
            else:
                logger.warning("no audio for %s", transcript.name)

    if files is not None:
        stems = set(files)
        pairs = [pair for pair in pairs if pair[0].stem in stems]
    return sorted(pairs, key=lambda pair: pair[0].name)


# --- Metric ------------------------------------------------------------------------------


def corpus_wer(
    references: Sequence[str], hypotheses: Sequence[str], normalizer: Callable[[str], str]
) -> float:
    """Word error rate over all recordings: total errors divided by total reference words."""
    import jiwer

    errors = words = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        normalized = normalizer(reference)
        if not normalized:
            continue
        output = jiwer.process_words(normalized, normalizer(hypothesis))
        errors += output.substitutions + output.deletions + output.insertions
        words += len(output.references[0])
    if words == 0:
        raise ValueError("no reference words to score")
    return errors / words
