import csv
import json

import numpy as np
import pytest

from xdfdet import cli, evaluate, model


def test_evaluate_csv_matches_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_splits", lambda args: ([], [], ["pair"]))
    monkeypatch.setattr(model, "load_model", lambda name, mixed_precision: object())
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.89, 0.21, 0.44, 0.65])
    monkeypatch.setattr(evaluate, "score_pairs", lambda model, pairs: (labels, scores))
    args = ["evaluate", "--data", str(tmp_path)]

    cli.main(args)
    default = capsys.readouterr().out
    expected = {key: round(float(value), 4) for key, value in evaluate.metrics(labels, scores).items()}
    assert default == json.dumps(expected, indent=2) + "\n"

    cli.main([*args, "--format", "json"])
    assert capsys.readouterr().out == default

    cli.main([*args, "--format", "csv"])
    header, row = csv.reader(capsys.readouterr().out.splitlines())
    assert header == ["auc", "f1", "brier", "logloss", "accuracy", "average_precision"]
    assert row == [str(expected[key]) for key in header]


def test_evaluate_rejects_unknown_format(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "--data", str(tmp_path), "--format", "xml"])
    assert exc.value.code == 2
