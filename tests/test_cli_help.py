import pytest

from xdfdet.cli import main


def test_version_needs_no_subcommand(capsys, monkeypatch):
    monkeypatch.setattr("xdfdet.cli.__version__", "9.8.7")
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out == "xdfdet 9.8.7\n"


@pytest.mark.parametrize("command", ["predict", "evaluate", "analyze"])
def test_model_help_lists_only_released_checkpoints(command, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])

    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert (
        "a released name (baseline, aug-standard, cutout-random, cutout-black, "
        "cutout-white, aug-cutout-random, aug-cutout-black, aug-cutout-white) "
        "or a .keras file"
    ) in help_text


def test_train_still_accepts_aug_intense(monkeypatch):
    args_seen = []
    monkeypatch.setattr("xdfdet.cli.cmd_train", args_seen.append)

    main(["train", "--data", "clips", "--config", "aug-intense", "--out", "model.keras"])

    assert args_seen[0].config == "aug-intense"


def test_predict_missing_video_reports_cleanly(tmp_path, capsys):
    missing = tmp_path / "missing.mp4"
    with pytest.raises(SystemExit) as exc:
        main(["predict", str(missing)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert f"predict: video not found: {missing}" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("command", ["predict", "evaluate", "analyze"])
@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf", "-inf", "abc"])
def test_invalid_threshold_is_argparse_error(command, value, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--threshold", value])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--threshold" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("command", ["predict", "evaluate", "analyze"])
def test_help_lists_threshold(command, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--threshold FLOAT" in help_text


def test_predict_unreadable_video_reports_cleanly(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(SystemExit) as exc:
        main(["predict", str(bad)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert f"predict: could not read frames from {bad}" in err
    assert "Traceback" not in err
