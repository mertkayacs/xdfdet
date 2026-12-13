import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from xdfdet import cli


@pytest.mark.parametrize("output", ["nested", "existing", "stdout"])
def test_analyze_json_output(tmp_path, monkeypatch, capsys, output):
    model = object()
    test_split = [("real.mp4", "fake.mp4")]
    load_model = Mock(return_value=model)
    analyze = Mock(return_value={"regions": {"nose": 12.5}})
    spread = Mock(return_value=2.5)
    monkeypatch.setattr(cli, "_splits", lambda args: ([], [], test_split))
    monkeypatch.setitem(sys.modules, "xdfdet.model", SimpleNamespace(load_model=load_model))
    monkeypatch.setitem(sys.modules, "xdfdet.explain", SimpleNamespace(
        analyze=analyze, spread_across_regions=spread,
    ))
    args = ["analyze", "--data", str(tmp_path), "--model", "fixture", "--max-per-case", "3"]
    expected = {"regions": {"nose": 12.5}, "spread_across_regions": 2.5}
    if output == "stdout":
        cli.main(args)
        assert json.loads(capsys.readouterr().out) == expected
    else:
        target = tmp_path / "reports" / "new" / "regions.json"
        if output == "existing":
            target.parent.mkdir(parents=True)
            target.write_text("old result")
        cli.main([*args, "--out", str(target)])
        assert json.loads(target.read_text()) == expected
        assert capsys.readouterr().out == ""
    load_model.assert_called_once_with("fixture")
    analyze.assert_called_once_with(model, test_split, max_per_case=3)
