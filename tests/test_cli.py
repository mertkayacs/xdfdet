import json

import pytest

from xdfdet.cli import main
from xdfdet.model import build_model


def test_predict_end_to_end(clip_tree, tmp_path, capsys):
    model = tmp_path / "m.keras"
    build_model(backbone_weights=None).save(model)
    main(["predict", str(clip_tree / "000.mp4"), "--model", str(model), "--gradcam", str(tmp_path / "cam.png")])
    out = json.loads(capsys.readouterr().out)
    assert 0 <= out["real_probability"] <= 1 and out["verdict"] in ("real", "fake")
    assert (tmp_path / "cam.png").exists() and len(out["regions"]) == 8


def test_predict_frame_scores_lists_each_frame(clip_tree, tmp_path, capsys):
    model = tmp_path / "m.keras"
    build_model(backbone_weights=None).save(model)
    main(["predict", str(clip_tree / "000.mp4"), "--model", str(model), "--frame-scores"])
    out = json.loads(capsys.readouterr().out)
    probs = out["frame_probabilities"]
    assert len(probs) == 12 and all(0 <= p <= 1 and p == round(p, 4) for p in probs)
    assert sum(probs) / len(probs) == pytest.approx(out["real_probability"], abs=1e-3)


def test_predict_without_frame_scores_keeps_the_shape(clip_tree, tmp_path, capsys):
    model = tmp_path / "m.keras"
    build_model(backbone_weights=None).save(model)
    main(["predict", str(clip_tree / "000.mp4"), "--model", str(model)])
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"video", "model", "real_probability", "verdict"}


def test_predict_gradcam_creates_the_missing_folder(clip_tree, tmp_path, capsys):
    model = tmp_path / "m.keras"
    build_model(backbone_weights=None).save(model)
    target = tmp_path / "missing" / "cam.png"
    main(["predict", str(clip_tree / "000.mp4"), "--model", str(model), "--gradcam", str(target)])
    out = json.loads(capsys.readouterr().out)
    assert target.exists() and out["gradcam"] == str(target)


def test_predict_missing_model_reports_cleanly(clip_tree, tmp_path, capsys):
    missing_model = tmp_path / "missing-model.keras"

    with pytest.raises(SystemExit) as exc:
        main([
            "predict",
            str(clip_tree / "000.mp4"),
            "--model",
            str(missing_model),
        ])

    assert exc.value.code == 1
    error = capsys.readouterr().err

    assert "predict:" in error
    assert "model file not found" in error
    assert str(missing_model) in error
    assert "baseline" in error
    assert "Traceback" not in error
