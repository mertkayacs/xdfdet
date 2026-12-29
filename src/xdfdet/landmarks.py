"""dlib 68-point facial landmarks and the eight regions used in the analysis."""

import bz2
import hashlib
import http.client
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2

PREDICTOR_URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
# The same file, mirrored on GitHub by dlib's author. Tried when dlib.net fails.
PREDICTOR_MIRROR_URL = (
    "https://github.com/davisking/dlib-models/raw/master/"
    "shape_predictor_68_face_landmarks.dat.bz2"
)
PREDICTOR_URLS = (PREDICTOR_URL, PREDICTOR_MIRROR_URL)
# SHA-256 of the decompressed model, so neither source can hand over another file.
PREDICTOR_SHA256 = "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f"
# Seconds to wait on a source, so one that accepts the connection and sends
# nothing cannot hang the download.
DOWNLOAD_TIMEOUT = 60

# Index ranges of the 68-point scheme. Left/right follow dlib's numbering.
REGIONS = {
    "jaw": range(17),
    "left_eyebrow": range(17, 22),
    "right_eyebrow": range(22, 27),
    "nose": range(27, 36),
    "left_eye": range(36, 42),
    "right_eye": range(42, 48),
    "outer_mouth": range(48, 60),
    "inner_mouth": range(60, 68),
}


def predictor_path():
    """Download dlib's landmark model once. It is not redistributed with this package
    because its training data (iBUG 300-W) is licensed for research use only."""
    cache = Path(os.environ.get("XDFDET_CACHE", Path.home() / ".cache" / "xdfdet"))
    path = cache / "shape_predictor_68_face_landmarks.dat"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        # dlib.net sometimes answers with an HTML page or times out, so try it
        # first, then the mirror, and keep the first download that is a bz2 file
        # whose decompressed bytes have the expected SHA-256.
        problems = []
        for url in PREDICTOR_URLS:
            model, problem = _download_predictor(url)
            if model is not None:
                path.write_bytes(model)
                break
            problems.append(f"{url}: {problem}")
        else:
            raise RuntimeError(
                "Could not download the landmark predictor from any source ("
                + "; ".join(problems)
                + f"). Download it manually, decompress it, and save it as {path}."
            )
    return path


def _download_predictor(url):
    """The decompressed model from one source, or None and the reason it failed."""
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as r:
            data = r.read()
    # HTTPException covers a connection that drops halfway (IncompleteRead),
    # which is not an OSError.
    except (OSError, http.client.HTTPException) as exc:
        return None, f"download failed ({exc})"
    if not data.startswith(b"BZh"):
        return None, "not a bz2 file"
    try:
        model = bz2.decompress(data)
    except (OSError, ValueError) as exc:
        return None, f"could not be decompressed ({exc})"
    if hashlib.sha256(model).hexdigest() != PREDICTOR_SHA256:
        return None, "SHA-256 does not match"
    return model, None


@lru_cache(maxsize=1)
def _dlib():
    import dlib
    return dlib.get_frontal_face_detector(), dlib.shape_predictor(str(predictor_path()))


def landmarks(frame):
    """68 (x, y) points for the first face dlib finds in an RGB frame, or None."""
    detector, predictor = _dlib()
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    faces = detector(gray)
    if len(faces) == 0:
        return None
    return [(p.x, p.y) for p in predictor(gray, faces[0]).parts()]
