import bz2

import pytest

from xdfdet import landmarks


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._data


def fake_urlopen(monkeypatch, responses):
    calls = []

    def urlopen(url):
        calls.append(url)
        return FakeResponse(responses[len(calls) - 1])

    monkeypatch.setattr(landmarks.urllib.request, "urlopen", urlopen)
    return calls


def test_predictor_path_retries_when_download_is_a_web_page(tmp_path, monkeypatch):
    monkeypatch.setenv("XDFDET_CACHE", str(tmp_path))
    calls = fake_urlopen(
        monkeypatch, [b"<html>not the predictor</html>", bz2.compress(b"model")]
    )

    path = landmarks.predictor_path()

    assert calls == [landmarks.PREDICTOR_URL] * 2
    assert path == tmp_path / "shape_predictor_68_face_landmarks.dat"
    assert path.read_bytes() == b"model"


def test_predictor_path_names_url_and_path_when_download_stays_a_web_page(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDFDET_CACHE", str(tmp_path))
    calls = fake_urlopen(monkeypatch, [b"<html>one</html>", b"<html>two</html>"])

    with pytest.raises(RuntimeError) as excinfo:
        landmarks.predictor_path()

    assert calls == [landmarks.PREDICTOR_URL] * 2
    assert landmarks.PREDICTOR_URL in str(excinfo.value)
    assert str(tmp_path / "shape_predictor_68_face_landmarks.dat") in str(
        excinfo.value
    )
    assert not (tmp_path / "shape_predictor_68_face_landmarks.dat").exists()
