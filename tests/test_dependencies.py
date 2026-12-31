"""Guard the dependency constraints needed for reproducible CI installs."""

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_numpy_capped_below_2_6_for_tensorflow_import() -> None:
    text = PYPROJECT.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    deps = data["project"]["dependencies"]

    assert "tensorflow==2.21.0" in deps
    assert "numpy>=1.26,<2.6" in deps

    # The cap is a temporary workaround: keep a comment naming the error so it
    # is obvious when it can be dropped after a TensorFlow release.
    assert "_tf_api_names" in text
