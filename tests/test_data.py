from pathlib import Path

import pytest

from xdfdet.cli import _splits
from xdfdet.data import pair_videos, split_pairs


def test_pairs_cycle_manipulations_with_fallback(clip_tree):
    pairs = pair_videos(clip_tree, manipulations=("FaceSwap", "Face2Face"))
    assert len(pairs) == 8
    for i, (real, fake) in enumerate(pairs):
        assert fake.split("/")[-1].startswith(real.split("/")[-1][:3] + "_")
    # video 001 prefers FaceSwap but only has Face2Face: the fallback keeps it
    assert "Face2Face" in pairs[1][1]


def test_split_is_seeded_and_disjoint():
    pairs = [(f"r{i}", f"f{i}") for i in range(100)]
    a = split_pairs(pairs, seed=42)
    assert a == split_pairs(pairs, seed=42)
    assert a != split_pairs(pairs, seed=1)
    train, val, test = a
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    assert not set(train) & set(val) | set(train) & set(test) | set(val) & set(test)


def _split_error(data):
    class Args:
        seed = 42
    Args.data = str(data)
    with pytest.raises(SystemExit) as exc:
        _splits(Args)
    assert exc.value.code != 0
    return str(exc.value.code)


def test_splits_reports_a_missing_folder(tmp_path):
    message = _split_error(tmp_path / "nope")
    assert "does not exist" in message
    assert str((tmp_path / "nope").resolve()) in message


def test_splits_reports_a_file_instead_of_a_folder(tmp_path):
    clip = tmp_path / "000.mp4"
    clip.write_bytes(b"")
    assert "is a file" in _split_error(clip)


def test_splits_reports_a_folder_without_pairs(tmp_path):
    (tmp_path / "video.mp4").write_bytes(b"")
    message = _split_error(tmp_path)
    assert "found no real/fake video pairs" in message
    assert "video.mp4" in message
    assert "<Manipulation>/000_003.mp4" in message


def test_splits_reports_an_empty_folder(tmp_path):
    message = _split_error(tmp_path)
    assert "no files" in message


def test_pairs_use_crop_extensions_in_path_order(tmp_path):
    folder = tmp_path / "FaceSwap"
    folder.mkdir()
    expected = []
    for i, ext in enumerate(("Mp4", "MOV", "aVi", "mkv")):
        real = tmp_path / f"{i:03}.{ext}"
        fake = folder / f"{i:03}_007.{ext.swapcase()}"
        expected.append((str(real), str(fake)))
    for real, fake in reversed(expected):
        Path(real).touch()
        Path(fake).touch()
    (tmp_path / "004.txt").touch()
    (folder / "004_007.mp4").touch()
    (folder / "000_001.txt").touch()

    assert pair_videos(tmp_path) == expected
    assert pair_videos(tmp_path, total=2) == expected[:2]
