import zipfile

import keras
import numpy as np
import pytest

from xdfdet import load_model
from xdfdet.cli import main
from xdfdet.evaluate import metrics
from xdfdet.explain import (
    case_of,
    gradcam,
    region_scores,
    spread_across_regions,
    video_gradcam,
)
from xdfdet.landmarks import landmarks
from xdfdet.model import build_model, video_loss


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = build_model(seq_len=12, backbone_weights=None)
    path = tmp_path_factory.mktemp("m") / "tiny.keras"
    m.save(path)
    return load_model(str(path))


def test_output_shape_and_range(model, face):
    from xdfdet.video import normalize
    x = np.stack([normalize(face)] * 12)[None]
    y = model.predict(x, verbose=0)
    assert y.shape == (1, 12, 1) and 0 <= y.min() and y.max() <= 1


def test_video_loss_uses_frame_mean():
    y_true = np.ones((1, 12, 1), np.float32)
    y_pred = np.full((1, 12, 1), 0.8, np.float32)
    assert np.isclose(float(video_loss(y_true, y_pred)[0]), -np.log(0.8), atol=1e-5)


def test_gradcam_and_regions(model, face):
    from xdfdet.video import normalize
    seq = np.stack([normalize(face)] * 12)
    cam = gradcam(model, seq[0])
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    assert video_gradcam(model, seq).shape == (224, 224)
    scores = region_scores(np.ones((224, 224), np.float32), landmarks(face))
    assert len(scores) == 8 and all(np.isclose(v, 100) for v in scores.values())


def test_cases_treat_fake_as_positive():
    assert case_of(0, 0.2) == "TP" and case_of(1, 0.9) == "TN"
    assert case_of(1, 0.2) == "FP" and case_of(0, 0.9) == "FN"
    assert spread_across_regions({"TP": {"mean": {"a": 10.0, "b": 30.0}}}) == {"TP": 10.0}


def test_metrics():
    m = metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.8, 0.3]))
    assert m["auc"] == 1 and m["f1"] == 1 and m["brier"] < 0.05


def test_load_model_reads_only_the_weights(tmp_path, face):
    from xdfdet.video import normalize
    saved = build_model(seq_len=12, backbone_weights=None)
    path = tmp_path / "saved.keras"
    saved.save(path)
    broken = tmp_path / "broken.keras"  # same weights, unreadable config
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(broken, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, b"not a model config" if item.filename == "config.json" else src.read(item))
    x = np.stack([normalize(face)] * 12)[None]
    assert np.allclose(load_model(str(broken)).predict(x, verbose=0), load_model(str(path)).predict(x, verbose=0))


@pytest.mark.parametrize("is_zip, reason", [
    (False, "invalid ZIP archive"),
    (True, "missing model.weights.h5"),
])
def test_predict_reports_invalid_model_archive(tmp_path, monkeypatch, capsys, is_zip, reason):
    checkpoint = tmp_path / "invalid.keras"
    if is_zip:
        with zipfile.ZipFile(checkpoint, "w") as archive:
            archive.writestr("metadata.json", "{}")
    else:
        checkpoint.write_text("not a ZIP archive", encoding="utf-8")
    video = tmp_path / "dummy.mp4"
    video.touch()
    monkeypatch.setattr("xdfdet.video.crop_faces", lambda _: [np.zeros((224, 224, 3), dtype=np.uint8)])
    monkeypatch.setattr("xdfdet.model.build_model", lambda **_: object())

    with pytest.raises(SystemExit) as exc:
        main(["predict", str(video), "--model", str(checkpoint)])

    assert exc.value.code == 1
    stderr = capsys.readouterr().err
    assert "predict:" in stderr and str(checkpoint) in stderr and reason in stderr
    assert "Traceback" not in stderr


def test_load_model_downloads_no_backbone_weights(tmp_path, monkeypatch):
    from keras.src.utils import (
        file_utils,  # the module keras.applications downloads through
    )
    path = tmp_path / "saved.keras"
    build_model(seq_len=12, backbone_weights=None).save(path)

    def refuse(*args, **kwargs):
        raise AssertionError(f"download attempted: {args} {kwargs}")
    monkeypatch.setattr(file_utils, "get_file", refuse)
    assert load_model(str(path)).output_shape == (None, 12, 1)


def test_backbone_keeps_the_imagenet_input_scaling():
    model = build_model(seq_len=12, backbone_weights=None)
    backbone = next(l.layer for l in model.layers if isinstance(getattr(l, "layer", None), keras.Model))
    names = [type(l).__name__ for l in backbone.layers]
    i = names.index("Normalization")
    assert names[i - 1:i + 2] == ["Rescaling", "Normalization", "Rescaling"]
    assert np.allclose(backbone.layers[i + 1].scale, 1 / np.sqrt([0.229, 0.224, 0.225]))


def test_video_gradcam_forwards_target(monkeypatch):
    from xdfdet import explain

    seen = []

    def stub_gradcam(model, frame, target="auto"):
        seen.append((int(frame[0, 0, 0]), target))
        return np.ones((4, 4), dtype=np.float32)

    monkeypatch.setattr(explain, "gradcam", stub_gradcam)
    frames = [np.full((4, 4, 3), i, dtype=np.float32) for i in range(10)]
    cam = explain.video_gradcam(object(), frames, target="fake")
    assert cam.shape == (4, 4)
    assert seen == [(i, "fake") for i in explain.GRADCAM_FRAMES]


def test_lost_checkpoint_is_reported():
    with pytest.raises(ValueError, match="aug-intense"):
        load_model("aug-intense")


def test_missing_local_model_fails_before_building_model(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing-model.keras"

    def fail_build(*args, **kwargs):
        pytest.fail("build_model should not be called for a missing model file")

    monkeypatch.setattr("xdfdet.model.build_model", fail_build)

    with pytest.raises(FileNotFoundError, match="missing-model.keras"):
        load_model(str(missing_path))
