from types import SimpleNamespace

import keras
import pytest

from xdfdet import load_model
from xdfdet import train as train_module
from xdfdet.model import build_model


@pytest.fixture
def caller_policy():
    """Run with a non-default caller policy and put the original policy back afterwards."""
    original = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
    yield "mixed_bfloat16"
    keras.mixed_precision.set_global_policy(original)


@pytest.fixture
def saved_model(tmp_path):
    path = tmp_path / "saved.keras"
    build_model(seq_len=12, backbone_weights=None).save(path)
    return path


def policy_name():
    return keras.mixed_precision.global_policy().name


def test_load_model_mixed_precision_builds_in_float16_and_restores_caller_policy(
    saved_model, caller_policy, monkeypatch
):
    seen = []
    real_build = build_model

    def spy(**kwargs):
        seen.append(policy_name())
        return real_build(**kwargs)

    monkeypatch.setattr("xdfdet.model.build_model", spy)
    model = load_model(str(saved_model), mixed_precision=True)

    assert seen == ["mixed_float16"]
    assert model.dtype_policy.name == "mixed_float16"
    assert policy_name() == caller_policy


def test_load_model_restores_caller_policy_when_weights_fail(tmp_path, caller_policy):
    broken = tmp_path / "broken.keras"
    broken.write_text("not a ZIP archive", encoding="utf-8")

    with pytest.raises(ValueError):
        load_model(str(broken), mixed_precision=True)

    assert policy_name() == caller_policy


def stub_training(monkeypatch, gpu, fit):
    monkeypatch.setattr(train_module.tf.config, "list_physical_devices", lambda kind=None: [SimpleNamespace(device_type="GPU")] if gpu else [])
    monkeypatch.setattr(train_module, "PairSequence", lambda *args, **kwargs: [])
    monkeypatch.setattr(keras.Model, "fit", fit)
    monkeypatch.setattr(keras.Model, "save", lambda self, path: None)


@pytest.mark.parametrize("fails", [False, True])
def test_gpu_training_uses_mixed_precision_and_restores_caller_policy(
    tmp_path, caller_policy, monkeypatch, fails
):
    seen = {}

    def fit(self, *args, **kwargs):
        seen["fit"] = policy_name()
        if fails:
            raise RuntimeError("fit failed")
        return keras.callbacks.History()

    stub_training(monkeypatch, gpu=True, fit=fit)
    real_build = train_module.build_model

    def spy(**kwargs):
        seen.setdefault("build", policy_name())
        model = real_build(**kwargs)
        seen["last_build"] = policy_name()
        return model

    monkeypatch.setattr(train_module, "build_model", spy)

    if fails:
        with pytest.raises(RuntimeError):
            train_module.train("baseline", [], [], str(tmp_path / "out.keras"), epochs=1)
    else:
        train_module.train("baseline", [], [], str(tmp_path / "out.keras"), epochs=1)
        assert seen["last_build"] == "float32"  # the saved release model is still float32

    assert seen["build"] == "mixed_float16"
    assert seen["fit"] == "mixed_float16"
    assert policy_name() == caller_policy


def test_cpu_training_leaves_caller_policy_unchanged(tmp_path, caller_policy, monkeypatch):
    seen = {}

    def fit(self, *args, **kwargs):
        seen["fit"] = policy_name()
        return keras.callbacks.History()

    stub_training(monkeypatch, gpu=False, fit=fit)
    train_module.train("baseline", [], [], str(tmp_path / "out.keras"), epochs=1)

    assert seen["fit"] == caller_policy
    assert policy_name() == caller_policy
