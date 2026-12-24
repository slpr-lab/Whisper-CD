import pytest

from whisper_cd.evaluation import (
    corpus_wer,
    detect_dataset_type,
    find_recordings,
    load_reference,
    normalize,
    normalize_coraal,
)

E21_HEADER = "token|speaker|ts|endTs|punctuation|case|tags|wer_tags\n"
E22_HEADER = "token|speaker|ts|endTs|punctuation|prepunctuation|case|tags\n"


@pytest.fixture
def nlp_dir(tmp_path):
    (tmp_path / "media").mkdir()
    references = tmp_path / "transcripts" / "nlp_references"
    references.mkdir(parents=True)
    for stem in ["c", "a", "b"]:
        (tmp_path / "media" / f"{stem}.mp3").touch()
        (references / f"{stem}.nlp").write_text(E21_HEADER)
    return tmp_path


@pytest.fixture
def coraal_dir(tmp_path):
    for region in ["VLD", "ATL"]:
        (tmp_path / region / "audio").mkdir(parents=True)
        (tmp_path / region / "transcripts").mkdir()
        (tmp_path / region / "audio" / f"{region}_1.wav").touch()
        (tmp_path / region / "transcripts" / f"{region}_1.txt").touch()
    (tmp_path / "VLD" / "transcripts" / "VLD_metadata.txt").touch()
    return tmp_path


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", ""),
        (E21_HEADER, ""),
        (E21_HEADER + "Good|0||||UC|[]|[]\nmorning|0|||,|LC|[]|[]\n", "Good morning,"),
        (E21_HEADER + "Hello|0||||UC|[]|[]\nbad|line\nWorld|0||||UC|[]|[]\n", "Hello World"),
        (E22_HEADER + 'Hello|0|||||UC|[]\nquote|0||||"|LC|[]\n', 'Hello "quote'),
    ],
)
def test_nlp_reference(tmp_path, content, expected):
    path = tmp_path / "test.nlp"
    path.write_text(content)
    assert load_reference(path) == expected


def test_coraal_reference(tmp_path):
    path = tmp_path / "test.txt"
    path.write_text(
        "Spkr\tStTime\tEnTime\tContent\n"
        "S1\t0.0\t1.0\tHello /RD-NAME-1/ world\n"
        "S1\t1.0\t2.0\t(pause 1.0)\n"
        "S2\t2.0\t3.0\tright\n"
    )
    assert load_reference(path) == "Hello  world right"


def test_finds_nlp_recordings(nlp_dir):
    (nlp_dir / "media" / "unmatched.mp3").touch()
    assert detect_dataset_type(nlp_dir) == "nlp"
    assert [audio.stem for audio, _ in find_recordings(nlp_dir)] == ["a", "b", "c"]
    assert [audio.stem for audio, _ in find_recordings(nlp_dir, files=["b"])] == ["b"]


def test_finds_coraal_recordings(coraal_dir):
    assert detect_dataset_type(coraal_dir) == "coraal"
    assert len(find_recordings(coraal_dir)) == 2
    assert [a.stem for a, _ in find_recordings(coraal_dir, regions=["vld"])] == ["VLD_1"]


def test_unknown_layout(tmp_path):
    (tmp_path / ".git" / "audio").mkdir(parents=True)
    (tmp_path / ".git" / "transcripts").mkdir()
    with pytest.raises(ValueError, match="unrecognized"):
        detect_dataset_type(tmp_path)


def test_normalize():
    assert normalize("  Hello,   World! ") == "hello world"
    assert normalize("") == ""


def test_normalize_coraal():
    text = "/RD-NAME-2/ I was bor- born <laugh> in [the] well-known /town/ (pause)"
    assert normalize_coraal(text) == "i was born in the well known town"


def test_corpus_wer_pools_errors():
    wer = corpus_wer(["a b c d", "e"], ["a b c d", "x"], str)
    assert wer == pytest.approx(1 / 5)
    with pytest.raises(ValueError, match="no reference words"):
        corpus_wer([""], ["a"], str)
