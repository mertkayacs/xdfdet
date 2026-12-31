import cv2
import numpy as np
import pytest
from conftest import write_clip

from xdfdet.video import (
    crop_faces,
    denormalize,
    frame_indices,
    normalize,
    read_evenly,
    read_frames,
    read_pair,
    write_video,
)


def test_frame_sampling_matches_original_runs():
    assert frame_indices(32, 12, step=3) == np.linspace(0, 31, 12, dtype=int).tolist()  # training
    assert frame_indices(32, 12, step=2) == list(range(0, 24, 2))                       # evaluation


def test_read_and_normalize(clip_tree):
    frames = read_frames(clip_tree / "000.mp4")
    assert len(frames) == 12 and frames[0].shape == (224, 224, 3) and frames[0].dtype == np.uint8
    x = normalize(frames[0])
    assert x.dtype == np.float32 and abs(x.mean()) < 3
    assert np.abs(denormalize(x).astype(int) - frames[0]).max() <= 1


def test_read_pair_is_aligned(clip_tree):
    real, fake = read_pair(clip_tree / "000.mp4", clip_tree / "FaceSwap" / "000_001.mp4")
    assert len(real) == len(fake) == 12
    assert np.abs(real[0][100:120, 100:130].astype(int) - fake[0][100:120, 100:130]).mean() > 50


def test_read_pair_repeats_both_previous_frames_when_real_read_fails(monkeypatch):
    from unittest.mock import Mock

    def frame(value):
        return np.full((2, 2, 3), value, dtype=np.uint8)

    def capture(values):
        cap = Mock()
        cap.get.return_value = len(values)
        cap.read.side_effect = [(False, None) if v is None else (True, frame(v)) for v in values]
        return cap

    clips = {"real": capture([1, 2, None, 4]), "fake": capture([11, 12, 13, 14])}
    monkeypatch.setattr(cv2, "VideoCapture", clips.__getitem__)

    real, fake = read_pair("real", "fake", count=4, step=1, size=2)

    assert len(real) == len(fake) == 4
    np.testing.assert_array_equal(real, [frame(1), frame(2), frame(2), frame(4)])
    np.testing.assert_array_equal(fake, [frame(11), frame(12), frame(12), frame(14)])


@pytest.mark.parametrize("count", [4, 32])
def test_read_evenly_matches_seeking(clip_tree, count):
    path = clip_tree / "000.mp4"
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    seeked = []
    for idx in np.linspace(0, total - 1, count, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        seeked.append(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB))
    frames = read_evenly(path, count)
    assert len(frames) == count and all(np.array_equal(a, b) for a, b in zip(frames, seeked))


def test_crop_faces_finds_the_face(clip_tree):
    crops = crop_faces(clip_tree / "000.mp4", frames=4)
    assert len(crops) == 4 and crops[0].shape == (224, 224, 3)


def test_crop_faces_without_face(tmp_path):
    write_clip(tmp_path / "empty.mp4", [np.full((224, 224, 3), 128, np.uint8)] * 8)
    with pytest.raises(ValueError):
        crop_faces(tmp_path / "empty.mp4", frames=4)


def test_read_evenly_missing_path(tmp_path):
    from xdfdet.video import VideoNotFound
    with pytest.raises(VideoNotFound):
        read_evenly(tmp_path / "missing.mp4", 4)


def test_read_evenly_unreadable_file(tmp_path):
    from xdfdet.video import VideoUnreadable
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoUnreadable):
        read_evenly(bad, 4)


def test_crop_faces_missing_path(tmp_path):
    from xdfdet.video import VideoNotFound
    with pytest.raises(VideoNotFound):
        crop_faces(tmp_path / "missing.mp4", frames=4)


def test_write_video_rejects_missing_parent(tmp_path):
    target = tmp_path / "missing" / "out.mp4"
    frame = np.zeros((32, 32, 3), np.uint8)
    with pytest.raises(ValueError) as exc:
        write_video([frame], target)
    assert str(target) in str(exc.value)
    assert not target.exists()


def test_write_video_releases_unopened_writer(tmp_path, monkeypatch):
    from unittest.mock import Mock

    target = tmp_path / "out.mp4"
    writer = Mock()
    writer.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", Mock(return_value=writer))
    with pytest.raises(ValueError) as exc:
        write_video([np.zeros((32, 32, 3), np.uint8)], target)
    assert str(target) in str(exc.value)
    writer.release.assert_called_once_with()
    writer.write.assert_not_called()

def test_read_pair_raises_when_real_or_fake_clip_unreadable(tmp_path):
    from xdfdet.video import VideoUnreadable

    good = tmp_path / "good.mp4"
    write_clip(good, [np.full((32, 32, 3), 120, np.uint8)] * 6)
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a video")

    with pytest.raises(VideoUnreadable) as exc_real:
        read_pair(bad, good, count=4, step=1, size=16)
    assert str(bad) in str(exc_real.value)

    with pytest.raises(VideoUnreadable) as exc_fake:
        read_pair(good, bad, count=4, step=1, size=16)
    assert str(bad) in str(exc_fake.value)
