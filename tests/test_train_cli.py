import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from xdfdet import cli

TRAIN_PAIRS = [("real.mp4", "fake.mp4")]
VAL_PAIRS = [("real2.mp4", "fake2.mp4")]


def stub_train(monkeypatch):
    train = Mock()
    monkeypatch.setattr(cli, "_splits", lambda args: (TRAIN_PAIRS, VAL_PAIRS, []))
    monkeypatch.setitem(sys.modules, "xdfdet.train", SimpleNamespace(train=train))
    return train


def train_args(tmp_path, out):
    return ["train", "--data", str(tmp_path), "--config", "baseline", "--out", str(out)]


def test_train_creates_output_directory_before_training(tmp_path, monkeypatch):
    train = stub_train(monkeypatch)
    out = tmp_path / "nested" / "model.keras"
    # The folder must already exist when training starts, not only at save time.
    train.side_effect = lambda *args: out.parent.is_dir() or pytest.fail(
        "output directory was not created before training"
    )

    cli.main(train_args(tmp_path, out))

    assert out.parent.is_dir()
    train.assert_called_once_with("baseline", TRAIN_PAIRS, VAL_PAIRS, str(out))


def test_train_simple_output_filename_stays_in_current_directory(tmp_path, monkeypatch):
    train = stub_train(monkeypatch)
    monkeypatch.chdir(tmp_path)

    cli.main(train_args(tmp_path, "model.keras"))

    train.assert_called_once_with("baseline", TRAIN_PAIRS, VAL_PAIRS, "model.keras")
    assert list(tmp_path.iterdir()) == []


def test_train_validation_failure_creates_no_output_directory(tmp_path, monkeypatch):
    train = Mock()
    monkeypatch.setitem(sys.modules, "xdfdet.train", SimpleNamespace(train=train))

    def invalid_splits(args):
        raise SystemExit("error: found no real/fake video pairs")

    monkeypatch.setattr(cli, "_splits", invalid_splits)
    out = tmp_path / "nested" / "model.keras"

    with pytest.raises(SystemExit):
        cli.main(train_args(tmp_path, out))

    assert not out.parent.exists()
    train.assert_not_called()
