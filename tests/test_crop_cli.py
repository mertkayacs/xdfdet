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
