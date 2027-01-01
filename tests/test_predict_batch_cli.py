import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from xdfdet import cli, video


class InferenceError(Exception):
    pass


@pytest.fixture
def prediction_stubs(monkeypatch):
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    model = object()
    load_model = Mock(return_value=model)
    video_score = Mock(return_value=0.625)

    def crop_faces(path):
        if Path(path).name == "bad.mp4":
            raise video.VideoUnreadable(f"could not read frames from {path}")
        return [frame]

    monkeypatch.setattr(video, "crop_faces", crop_faces)
    monkeypatch.setitem(sys.modules, "tensorflow.errors", SimpleNamespace(OpError=InferenceError))
    frame_probabilities = Mock(return_value=np.array([0.5, 0.75, 0.62504], dtype=np.float32))
    monkeypatch.setitem(sys.modules, "xdfdet.model", SimpleNamespace(
        load_model=load_model, video_score=video_score, frame_probabilities=frame_probabilities,
    ))
    gradcam_calls = []
    monkeypatch.setitem(sys.modules, "xdfdet.explain", SimpleNamespace(
        video_gradcam=lambda model, seq, target="auto": gradcam_calls.append(target),
        overlay=lambda frame, cam: frame,
        region_scores=lambda cam, points: {},
    ))
    monkeypatch.setitem(sys.modules, "xdfdet.landmarks", SimpleNamespace(
        landmarks=lambda frame: None,
    ))
    load_model.gradcam_calls = gradcam_calls
    return load_model, video_score, model


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return str(path)


def test_predict_single_preserves_json(tmp_path, capsys, prediction_stubs):
    load_model, video_score, model = prediction_stubs
    path = touch(tmp_path / "single.mp4")
    cam = tmp_path / "heatmap.png"
    cli.main(["predict", path, "--gradcam", str(cam)])
    expected = {"video": path, "model": cli.DEFAULT_MODEL, "real_probability": 0.625,
                "verdict": "real", "gradcam": str(cam)}
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"
    assert cam.is_file()
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)
    assert video_score.call_args.args[0] is model
    assert load_model.gradcam_calls == ["auto"]


def test_predict_gradcam_target_single_batch_and_requires_gradcam(tmp_path, capsys, prediction_stubs):
    load_model, _, _ = prediction_stubs
    first = touch(tmp_path / "one.mp4")
    second = touch(tmp_path / "two.mp4")
    cam = tmp_path / "fake.png"
    cli.main(["predict", first, "--gradcam", str(cam), "--gradcam-target", "fake"])
    assert load_model.gradcam_calls == ["fake"]

    load_model.gradcam_calls.clear()
    cam_dir = tmp_path / "cams"
    cli.main(["predict", first, second, "--gradcam", str(cam_dir), "--gradcam-target", "real"])
    assert load_model.gradcam_calls == ["real", "real"]

    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", first, "--gradcam-target", "fake"])
    assert exc.value.code == 2
    assert "--gradcam-target requires --gradcam" in capsys.readouterr().err


@pytest.mark.parametrize("threshold, verdict", [
    (0, "real"), (0.625, "real"), (0.7, "fake"), (1, "fake"),
])
def test_predict_threshold_verdict(tmp_path, capsys, prediction_stubs, threshold, verdict):
    paths = [touch(tmp_path / name) for name in ("a.mp4", "b.mp4")]
    cli.main(["predict", paths[0], "--threshold", str(threshold)])
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict
    cli.main(["predict", *paths, "--threshold", str(threshold)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["verdict"] for row in rows] == [verdict, verdict]


def test_predict_single_out_matches_stdout(tmp_path, capsys, prediction_stubs):
    path = touch(tmp_path / "clip.mp4")
    target = tmp_path / "results" / "prediction.json"
    cli.main(["predict", path])
    expected = capsys.readouterr().out

    cli.main(["predict", path, "--out", str(target)])
    assert capsys.readouterr().out == ""
    assert target.read_text() == expected


def test_predict_batch_out_streams_rows_and_preserves_failure(tmp_path, capsys, monkeypatch, prediction_stubs):
    paths = [touch(tmp_path / name) for name in ("z.mp4", "bad.mp4", "a.mp4")]
    target = tmp_path / "batch.jsonl"
    target.write_text("stale results\n")
    predict = cli._predict_video
    snapshots = []

    def observe(*args):
        snapshots.append(target.read_text())
        return predict(*args)

    monkeypatch.setattr(cli, "_predict_video", observe)
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", *paths, "--out", str(target)])

    assert exc.value.code == 1
    assert capsys.readouterr().out == ""
    lines = target.read_text().splitlines(keepends=True)
    assert snapshots == ["", lines[0], lines[0] + lines[1]]
    rows = [json.loads(line) for line in lines]
    assert [row["video"] for row in rows] == paths
    assert rows[0]["verdict"] == rows[2]["verdict"] == "real"
    assert "could not read" in rows[1]["error"]


def test_predict_out_preserves_input_video(tmp_path, capsys, prediction_stubs):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"keep this video")
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", str(tmp_path), "--out", str(clip)])
    assert exc.value.code == 1
    assert "input video" in capsys.readouterr().err
    assert clip.read_bytes() == b"keep this video"


def test_predict_batch_keeps_order_and_continues_after_errors(tmp_path, capsys, prediction_stubs):
    load_model, video_score, model = prediction_stubs
    paths = [touch(tmp_path / "z.mp4"), str(tmp_path / "missing.mp4"),
             touch(tmp_path / "bad.mp4"), touch(tmp_path / "a.mp4")]
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", *paths])
    assert exc.value.code == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["video"] for row in rows] == paths
    assert rows[0]["verdict"] == rows[3]["verdict"] == "real"
    assert "not found" in rows[1]["error"]
    assert "could not read" in rows[2]["error"]
    assert "verdict" not in rows[1] and "verdict" not in rows[2]
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)
    assert video_score.call_count == 2
    assert all(call.args[0] is model for call in video_score.call_args_list)


def test_predict_batch_skips_overlapping_directories(tmp_path, capsys, prediction_stubs):
    _, video_score, _ = prediction_stubs
    source = tmp_path / "clips"
    first = touch(source / "a.mp4")
    second = touch(source / "sub" / "b.mp4")
    cli.main(["predict", str(source), str(source / "sub")])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["video"] for row in rows] == [first, second]
    assert video_score.call_count == 2


def test_predict_batch_skips_repeated_paths_in_first_occurrence_order(tmp_path, capsys, prediction_stubs):
    _, video_score, _ = prediction_stubs
    first = touch(tmp_path / "z.mp4")
    second = touch(tmp_path / "a.mp4")
    cli.main(["predict", first, second, first])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["video"] for row in rows] == [first, second]
    assert video_score.call_count == 2


def test_predict_folder_and_distinct_gradcam_paths(tmp_path, capsys, prediction_stubs):
    load_model, _, _ = prediction_stubs
    source = tmp_path / "clips"
    second = touch(source / "z" / "clip.MP4")
    first = touch(source / "a" / "clip.MP4")
    third = touch(source / "other.mov")
    touch(source / "notes.txt")
    (source / "folder.avi").mkdir()
    target = tmp_path / "heatmaps"
    cli.main(["predict", str(source), "--gradcam", str(target)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["video"] for row in rows] == [first, third, second]
    outputs = [Path(row["gradcam"]) for row in rows]
    assert len(set(outputs)) == 3
    assert all(p.parent == target and p.is_file() for p in outputs)
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)


def test_predict_folder_with_one_video_is_batch(tmp_path, capsys, prediction_stubs):
    source = tmp_path / "clips"
    path = touch(source / "single.mp4")
    target = tmp_path / "heatmaps"
    cli.main(["predict", str(source), "--gradcam", str(target)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["video"] == path
    assert Path(row["gradcam"]).parent == target


def test_predict_empty_folder_does_not_load_model(tmp_path, capsys, prediction_stubs):
    load_model, _, _ = prediction_stubs
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", str(source)])
    assert exc.value.code == 1
    assert "no videos" in capsys.readouterr().err
    load_model.assert_not_called()


def test_predict_batch_gradcam_rejects_existing_file(tmp_path, capsys, prediction_stubs):
    load_model, _, _ = prediction_stubs
    paths = [touch(tmp_path / "a.mp4"), touch(tmp_path / "b.mp4")]
    output = tmp_path / "existing.png"
    output.write_text("keep me")
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", *paths, "--gradcam", str(output)])
    assert exc.value.code == 1
    assert "directory" in capsys.readouterr().err
    assert output.read_text() == "keep me"
    load_model.assert_not_called()


def test_predict_single_missing_preserves_error(tmp_path, capsys, prediction_stubs):
    load_model, _, _ = prediction_stubs
    path = tmp_path / "missing.mp4"
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"predict: video not found: {path}\n"
    load_model.assert_not_called()


@pytest.mark.parametrize("error_type", [RuntimeError, cv2.error, InferenceError])
def test_predict_single_reports_inference_error_cleanly(tmp_path, capsys, prediction_stubs, error_type):
    _, video_score, _ = prediction_stubs
    path = touch(tmp_path / "clip.mp4")
    video_score.side_effect = error_type("inference failed")
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", path, "--out", str(tmp_path / "result.json")])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "predict: inference failed\n"
    assert not (tmp_path / "result.json").exists()


def test_predict_batch_continues_after_gradcam_failure(tmp_path, capsys, monkeypatch, prediction_stubs):
    load_model, _, _ = prediction_stubs
    first = touch(tmp_path / "a.mp4")
    second = touch(tmp_path / "b.mp4")
    real_write = cv2.imwrite

    def write(path, image):
        return False if "0001-" in Path(path).name else real_write(path, image)

    monkeypatch.setattr(cv2, "imwrite", write)
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", first, second, "--gradcam", str(tmp_path / "cams")])
    assert exc.value.code == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "could not write Grad-CAM" in rows[0]["error"]
    assert rows[1]["verdict"] == "real"
    assert Path(rows[1]["gradcam"]).is_file()
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)


def test_predict_batch_reads_two_real_clips(clip_tree, capsys, monkeypatch, prediction_stubs):
    load_model, video_score, _ = prediction_stubs
    monkeypatch.setattr(video, "crop_faces", lambda path: video.read_evenly(path, 12))
    paths = [str(clip_tree / "000.mp4"), str(clip_tree / "001.mp4")]
    cli.main(["predict", *paths])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["video"] for row in rows] == paths
    assert all(row["verdict"] == "real" for row in rows)
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)
    assert video_score.call_count == 2
    assert all(call.args[1].shape == (12, 224, 224, 3) for call in video_score.call_args_list)


@pytest.mark.parametrize("error_type", [RuntimeError, cv2.error, InferenceError])
def test_predict_batch_continues_after_inference_error(tmp_path, capsys, prediction_stubs, error_type):
    load_model, video_score, _ = prediction_stubs
    first = touch(tmp_path / "a.mp4")
    second = touch(tmp_path / "b.mp4")
    video_score.side_effect = [error_type("inference failed"), 0.625]
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", first, second])
    assert exc.value.code == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["error"] == "inference failed"
    assert rows[1]["verdict"] == "real"
    load_model.assert_called_once_with(cli.DEFAULT_MODEL)


def test_predict_frame_scores_keeps_input_order(tmp_path, capsys, prediction_stubs):
    _, video_score, _ = prediction_stubs
    path = touch(tmp_path / "clip.mp4")
    cli.main(["predict", path, "--frame-scores"])
    out = json.loads(capsys.readouterr().out)
    assert out["frame_probabilities"] == [0.5, 0.75, 0.625]
    assert out["real_probability"] == 0.625 and out["verdict"] == "real"
    video_score.assert_not_called()


def test_predict_batch_frame_scores_adds_the_field_to_each_row(tmp_path, capsys, prediction_stubs):
    paths = [touch(tmp_path / "a.mp4"), touch(tmp_path / "b.mp4")]
    cli.main(["predict", *paths, "--frame-scores"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["frame_probabilities"] for row in rows] == [[0.5, 0.75, 0.625]] * 2


def test_predict_out_existing_directory_exits_1_without_traceback(tmp_path, capsys, prediction_stubs):
    clip = touch(tmp_path / "clip.mp4")
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", clip, "--out", str(out_dir)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "predict:" in err
    assert str(out_dir) in err
    assert "Traceback" not in err


@pytest.mark.parametrize("batch", [False, True])
def test_predict_rejects_json_at_overlay_path(tmp_path, capsys, prediction_stubs, batch):
    load_model, _, _ = prediction_stubs
    videos = [touch(tmp_path / "first.mp4")]
    if batch:
        videos.append(touch(tmp_path / "second.mp4"))
    cam = tmp_path / "cams" if batch else tmp_path / "heatmap.png"
    target = cam / "0002-second.mp4.png" if batch else cam

    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", *videos, "--gradcam", str(cam), "--out", str(target)])
    assert exc.value.code == 1
    assert "--out" in capsys.readouterr().err
    assert not target.exists()
    load_model.assert_not_called()


def test_predict_rejects_hard_link_to_overlay(tmp_path, capsys, prediction_stubs):
    video_path = touch(tmp_path / "clip.mp4")
    cam = tmp_path / "heatmap.png"
    cam.write_bytes(b"previous image")
    target = tmp_path / "report.json"
    target.hardlink_to(cam)

    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", video_path, "--gradcam", str(cam), "--out", str(target)])
    assert exc.value.code == 1
    assert "--out" in capsys.readouterr().err
    assert cam.read_bytes() == b"previous image"
