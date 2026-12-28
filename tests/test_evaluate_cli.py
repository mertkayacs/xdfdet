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


def _run_evaluate(tmp_path, monkeypatch, capsys, scores, threshold=None):
    labels = np.array([1, 0, 1, 0])
    monkeypatch.setattr(cli, "_splits", lambda args: ([], [], ["pair"]))
    monkeypatch.setattr(model, "load_model", lambda name, mixed_precision: object())
    monkeypatch.setattr(evaluate, "score_pairs", lambda model, pairs: (labels, scores))
    args = ["evaluate", "--data", str(tmp_path)]
    if threshold is not None:
        args += ["--threshold", str(threshold)]
    cli.main(args)
    return json.loads(capsys.readouterr().out)


def test_evaluate_threshold_changes_only_f1_and_accuracy(tmp_path, monkeypatch, capsys):
    scores = np.array([0.89, 0.21, 0.44, 0.65])
    default = _run_evaluate(tmp_path, monkeypatch, capsys, scores)
    raised = _run_evaluate(tmp_path, monkeypatch, capsys, scores, threshold=0.7)
    assert default["f1"] == 0.5
    assert default["accuracy"] == 0.5
    assert raised["f1"] == round(2 / 3, 4)
    assert raised["accuracy"] == 0.75
    for key in ("auc", "brier", "logloss", "average_precision"):
        assert raised[key] == default[key]


def test_evaluate_score_equal_to_threshold_is_not_predicted_real(
    tmp_path, monkeypatch, capsys,
):
    result = _run_evaluate(
        tmp_path, monkeypatch, capsys, np.array([0.625] * 4), threshold=0.625,
    )
    assert result["f1"] == 0.0
    assert result["accuracy"] == 0.5


def test_evaluate_rejects_unknown_format(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "--data", str(tmp_path), "--format", "xml"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [([], False), (["--mixed-precision"], True)],
)
def test_evaluate_forwards_mixed_precision(tmp_path, monkeypatch, extra_args, expected):
    seen = {}
    monkeypatch.setattr(cli, "_splits", lambda args: ([], [], ["pair"]))

    def fake_load_model(name, mixed_precision):
        seen["mixed_precision"] = mixed_precision
        return object()

    monkeypatch.setattr(model, "load_model", fake_load_model)
    labels = np.array([1, 0])
    scores = np.array([0.9, 0.1])
    monkeypatch.setattr(evaluate, "score_pairs", lambda model, pairs: (labels, scores))

    cli.main(["evaluate", "--data", str(tmp_path), *extra_args])

    assert seen["mixed_precision"] is expected
