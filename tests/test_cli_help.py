import pytest

from xdfdet.cli import main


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
