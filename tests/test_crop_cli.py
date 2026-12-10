import subprocess
import sys

import pytest


@pytest.mark.parametrize("source_kind", ["missing", "file"])
def test_crop_rejects_non_directory_source(tmp_path, source_kind):
    source = tmp_path / "source videos"
    destination = tmp_path / "cropped videos"
    if source_kind == "file":
        source.write_text("not a directory")

    result = subprocess.run(
        [sys.executable, "-m", "xdfdet.cli", "crop", str(source), str(destination)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert str(source) in result.stderr
    assert "directory" in result.stderr
    assert not destination.exists()


def test_crop_accepts_empty_directory(tmp_path):
    source = tmp_path / "source videos"
    source.mkdir()
    destination = tmp_path / "cropped videos"

    result = subprocess.run(
        [sys.executable, "-m", "xdfdet.cli", "crop", str(source), str(destination)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout == result.stderr == ""
    assert list(source.iterdir()) == []
    assert not destination.exists()


def test_crop_skips_unopened_output_and_continues(tmp_path, monkeypatch, capsys):
    from argparse import Namespace
    from unittest.mock import Mock

    import cv2
    import numpy as np

    from xdfdet import video
    from xdfdet.cli import cmd_crop

    source = tmp_path / "source"
    source.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (source / name).touch()
    destination = tmp_path / "output"
    frame = np.zeros((32, 32, 3), np.uint8)
    monkeypatch.setattr(video, "crop_faces", lambda path: [frame])
    failed, good = Mock(), Mock()
    failed.isOpened.return_value = False
    good.isOpened.return_value = True
    factory = Mock(side_effect=[failed, good])
    monkeypatch.setattr(cv2, "VideoWriter", factory)

    cmd_crop(Namespace(src=source, dst=destination))

    assert factory.call_count == 2
    failed.write.assert_not_called()
    failed.release.assert_called_once_with()
    good.write.assert_called_once()
    good.release.assert_called_once_with()
    assert "skip:" in capsys.readouterr().err
