import bz2
import hashlib
import http.client
import urllib.error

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
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


def fake_urlopen(monkeypatch, responses):
    calls = []

    def urlopen(url, timeout=None):
        assert timeout == landmarks.DOWNLOAD_TIMEOUT
        calls.append(url)
        response = responses[len(calls) - 1]
        if isinstance(response, urllib.error.URLError):
            raise response
        return FakeResponse(response)

    monkeypatch.setattr(landmarks.urllib.request, "urlopen", urlopen)
    return calls


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDFDET_CACHE", str(tmp_path))
    monkeypatch.setattr(
        landmarks, "PREDICTOR_SHA256", hashlib.sha256(b"model").hexdigest()
    )
    return tmp_path / "shape_predictor_68_face_landmarks.dat"


def test_predictor_path_uses_dlib_net_when_it_sends_the_file(cache, monkeypatch):
    calls = fake_urlopen(monkeypatch, [bz2.compress(b"model")])

    assert landmarks.predictor_path() == cache
    assert calls == [landmarks.PREDICTOR_URL]
    assert cache.read_bytes() == b"model"


def test_predictor_path_falls_back_to_the_mirror_when_dlib_net_sends_a_web_page(
    cache, monkeypatch
):
    calls = fake_urlopen(
        monkeypatch, [b"<html>not the predictor</html>", bz2.compress(b"model")]
    )

    assert landmarks.predictor_path() == cache
    assert calls == [landmarks.PREDICTOR_URL, landmarks.PREDICTOR_MIRROR_URL]
    assert cache.read_bytes() == b"model"


def test_predictor_path_falls_back_to_the_mirror_when_dlib_net_times_out(
    cache, monkeypatch
):
    calls = fake_urlopen(
        monkeypatch, [urllib.error.URLError("timed out"), bz2.compress(b"model")]
    )

    assert landmarks.predictor_path() == cache
    assert calls == [landmarks.PREDICTOR_URL, landmarks.PREDICTOR_MIRROR_URL]


def test_predictor_path_falls_back_to_the_mirror_when_dlib_net_drops_the_connection(
    cache, monkeypatch
):
    calls = fake_urlopen(
        monkeypatch,
        [http.client.IncompleteRead(b"BZh", 1000), bz2.compress(b"model")],
    )

    assert landmarks.predictor_path() == cache
    assert calls == [landmarks.PREDICTOR_URL, landmarks.PREDICTOR_MIRROR_URL]
    assert cache.read_bytes() == b"model"


def test_predictor_path_rejects_a_bz2_file_with_the_wrong_checksum(
    cache, monkeypatch
):
    calls = fake_urlopen(
        monkeypatch, [bz2.compress(b"another file"), bz2.compress(b"model")]
    )

    assert landmarks.predictor_path() == cache
    assert calls == [landmarks.PREDICTOR_URL, landmarks.PREDICTOR_MIRROR_URL]
    assert cache.read_bytes() == b"model"


def test_predictor_path_names_both_urls_and_the_path_when_every_source_fails(
    cache, monkeypatch
):
    calls = fake_urlopen(
        monkeypatch, [b"<html>one</html>", bz2.compress(b"another file")]
    )

    with pytest.raises(RuntimeError) as excinfo:
        landmarks.predictor_path()

    message = str(excinfo.value)
    assert calls == [landmarks.PREDICTOR_URL, landmarks.PREDICTOR_MIRROR_URL]
    assert f"{landmarks.PREDICTOR_URL}: not a bz2 file" in message
    assert f"{landmarks.PREDICTOR_MIRROR_URL}: SHA-256 does not match" in message
    assert str(cache) in message
    assert not cache.exists()
