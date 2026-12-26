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
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (source / name).touch()
    destination = tmp_path / "output"
    destination.mkdir()
    (destination / "a.mp4").touch()
    frame = np.zeros((32, 32, 3), np.uint8)
    monkeypatch.setattr(video, "crop_faces", lambda path, frames: [frame])
    failed, good = Mock(), Mock()
    failed.isOpened.return_value = False
    good.isOpened.return_value = True
    factory = Mock(side_effect=[failed, good])
    monkeypatch.setattr(cv2, "VideoWriter", factory)

    cmd_crop(Namespace(src=source, dst=destination, frames=32))

    assert factory.call_count == 2
    failed.write.assert_not_called()
    failed.release.assert_called_once_with()
    good.write.assert_called_once()
    good.release.assert_called_once_with()
    captured = capsys.readouterr()
    assert "skip:" in captured.err
    assert "crop: 1 written, 1 already present, 1 failed." in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("options, expected", [([], 32), (["--frames", "8"], 8)])
def test_crop_passes_frames_to_every_video(tmp_path, monkeypatch, options, expected):
    from xdfdet import video
    from xdfdet.cli import main

    source = tmp_path / "source"
    source.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (source / name).touch()
    seen, written = [], []

    def fake_crop(path, frames):
        seen.append((path.name, frames))
        return ["frame"] * frames

    monkeypatch.setattr(video, "crop_faces", fake_crop)
    monkeypatch.setattr(video, "write_video", lambda frames, path: written.append(len(frames)))

    main(["crop", str(source), str(tmp_path / "output"), *options])

    assert seen == [("a.mp4", expected), ("b.mp4", expected)]
    assert written == [expected, expected]


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "many"])
def test_crop_rejects_invalid_frames(tmp_path, capsys, value):
    from xdfdet.cli import main

    with pytest.raises(SystemExit) as error:
        main(["crop", str(tmp_path), str(tmp_path / "output"), "--frames", value])

    assert error.value.code == 2
    assert "--frames" in capsys.readouterr().err


def test_crop_discovers_video_files_in_relative_path_order(tmp_path, monkeypatch):
    from xdfdet import video
    from xdfdet.cli import main

    source = tmp_path / "source"
    output = tmp_path / "output"
    expected = ["A.MP4", "b/sub.MoV", "c.avi", "d.MKV"]
    for name in [*reversed(expected), "notes.txt", "clip.mp4.bak"]:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (source / "folder.mp4").mkdir()
    written = []

    def fake_write(original, target):
        assert target == output / original.relative_to(source)
        written.append(target.relative_to(output).as_posix())

    monkeypatch.setattr(video, "crop_faces", lambda path, frames: path)
    monkeypatch.setattr(video, "write_video", fake_write)

    main(["crop", str(source), str(output)])

    assert written == expected


def test_crop_help_explains_frames_and_extensions(capsys):
    from xdfdet.cli import main

    with pytest.raises(SystemExit) as error:
        main(["crop", "--help"])

    text = " ".join(capsys.readouterr().out.split())
    assert error.value.code == 0
    assert "default: 32" in text
    for extension in (".mp4", ".mov", ".avi", ".mkv"):
        assert extension in text
    assert "reported scores use 32-frame crops, which training and evaluation sample from" in text
