import sys
import types

import numpy as np

for _name in ("tensorflow", "keras"):
    if _name not in sys.modules:
        try:
            __import__(_name)
        except ModuleNotFoundError:
            sys.modules[_name] = types.ModuleType(_name)

from xdfdet.explain import analyze


def _setup(monkeypatch, *, scores, cams=None, points=None, region_rows):
    """Wire analyze() to pure in-memory fakes keyed by frame token."""
    monkeypatch.setattr("xdfdet.explain.read_pair", lambda real, fake, step=10: ([f"r:{real}"], [f"f:{fake}"]))
    monkeypatch.setattr("xdfdet.explain.normalize", lambda frame: f"n:{frame}")
    monkeypatch.setattr("xdfdet.explain.denormalize", lambda frame: f"d:{frame}")
    monkeypatch.setattr("xdfdet.explain.video_score", lambda model, seq: scores[str(seq[0])])
    monkeypatch.setattr("xdfdet.explain.video_gradcam", lambda model, seq: (cams or str)(seq[0]) if callable(cams) else str(seq[0]))
    if points is None:
        points = lambda frame: object()
    monkeypatch.setattr("xdfdet.explain.landmarks", points)
    monkeypatch.setattr("xdfdet.explain.region_scores", lambda cam, pts: region_rows[cam])
    monkeypatch.setattr("xdfdet.explain.REGIONS", {"a": range(1), "b": range(1)})


def test_analyze_buckets_tp_tn_fp_fn_by_case_and_pair(monkeypatch):
    # 4 pairs * (real,label=1 + fake,label=0) = 8 items covering all 4 outcomes.
    # case_of: label==0 is fake-positive class; score < 0.5 predicts fake.
    pairs = [("r1", "f1"), ("r2", "f2"), ("r3", "f3"), ("r4", "f4")]
    scores = {
        "n:r:r1": 0.9, "n:f:f1": 0.1,  # TN, TP
        "n:r:r2": 0.9, "n:f:f2": 0.1,  # TN, TP
        "n:r:r3": 0.2, "n:f:f3": 0.8,  # FP, FN
        "n:r:r4": 0.2, "n:f:f4": 0.8,  # FP, FN
    }
    # unique per item so exact aggregates prove which (case,pair) landed where
    ids = {"n:r:r1": 10.0, "n:f:f1": 20.0, "n:r:r2": 30.0, "n:f:f2": 40.0,
           "n:r:r3": 50.0, "n:f:f3": 60.0, "n:r:r4": 70.0, "n:f:f4": 80.0}
    _setup(monkeypatch, scores=scores, region_rows={k: {"a": v, "b": 0.0} for k, v in ids.items()})

    result = analyze(object(), pairs, max_per_case=10, seed=0)

    assert result["TN"] == {"n": 2, "mean": {"a": 20.0, "b": 0.0}, "std": {"a": 10.0, "b": 0.0}}  # r1,r2
    assert result["TP"] == {"n": 2, "mean": {"a": 30.0, "b": 0.0}, "std": {"a": 10.0, "b": 0.0}}  # f1,f2
    assert result["FP"] == {"n": 2, "mean": {"a": 60.0, "b": 0.0}, "std": {"a": 10.0, "b": 0.0}}  # r3,r4
    assert result["FN"] == {"n": 2, "mean": {"a": 70.0, "b": 0.0}, "std": {"a": 10.0, "b": 0.0}}  # f3,f4


def test_analyze_threshold_moves_videos_between_buckets(monkeypatch):
    pairs = [("r1", "f1")]
    scores = {"n:r:r1": 0.625, "n:f:f1": 0.625}
    _setup(monkeypatch, scores=scores, region_rows={
        "n:r:r1": {"a": 1.0, "b": 0.0}, "n:f:f1": {"a": 1.0, "b": 0.0},
    })
    default = analyze(object(), pairs)
    assert (default["TN"]["n"], default["FN"]["n"]) == (1, 1)
    raised = analyze(object(), pairs, threshold=0.7)
    assert (raised["FP"]["n"], raised["TP"]["n"]) == (1, 1)
    boundary = analyze(object(), pairs, threshold=0.625)
    assert {case: boundary[case]["n"] for case in boundary} == {
        case: default[case]["n"] for case in default
    }


def test_analyze_omits_rows_without_landmarks(monkeypatch):
    pairs = [("r1", "f1"), ("r2", "f2")]
    scores = {"n:r:r1": 0.9, "n:f:f1": 0.9, "n:r:r2": 0.9, "n:f:f2": 0.9}  # all TN
    ids = {"n:r:r1": 10.0, "n:f:f1": 30.0, "n:r:r2": 20.0, "n:f:f2": 40.0}
    # landmarks missing for r2's real frame only
    points = lambda frame: None if frame == "d:n:r:r2" else object()
    _setup(monkeypatch, scores=scores, points=points,
           region_rows={k: {"a": v, "b": 0.0} for k, v in ids.items()})

    result = analyze(object(), pairs, max_per_case=10, seed=0)

    assert result["TN"]["n"] == 1
    assert result["TN"]["mean"] == {"a": 10.0, "b": 0.0}
    assert result["TN"]["std"] == {"a": 0.0, "b": 0.0}


def test_analyze_reports_exact_regional_mean_and_population_std(monkeypatch):
    # single-case (TN) rows with known values; np.std default is population (ddof=0)
    pairs = [("r1", "f1"), ("r2", "f2"), ("r3", "f3")]
    scores = {f"n:r:r{i}": 0.9 for i in (1, 2, 3)}
    scores.update({f"n:f:f{i}": 0.9 for i in (1, 2, 3)})  # fake + score>=0.5 = FN
    rows = {
        "n:r:r1": {"a": 2.0, "b": 10.0},
        "n:r:r2": {"a": 4.0, "b": 20.0},
        "n:r:r3": {"a": 6.0, "b": 30.0},
    }
    rows.update({f"n:f:f{i}": {"a": 0.0, "b": 0.0} for i in (1, 2, 3)})
    _setup(monkeypatch, scores=scores, region_rows=rows)

    result = analyze(object(), pairs, max_per_case=10, seed=0)["TN"]

    assert result["n"] == 3
    assert result["mean"] == {"a": 4.0, "b": 20.0}
    # population std: sqrt(((2-4)^2 + (4-4)^2 + (6-4)^2)/3) = sqrt(8/3)
    assert result["std"] == {"a": float(np.std([2.0, 4.0, 6.0])), "b": float(np.std([10.0, 20.0, 30.0]))}


def test_analyze_limits_each_case_with_seeded_sampling(monkeypatch):
    pairs = [(f"r{i}", f"f{i}") for i in range(5)]
    scores = {}
    rows = {}
    for i in range(5):
        scores[f"n:r:r{i}"] = 0.9  # TN
        scores[f"n:f:f{i}"] = 0.1  # TP
        rows[f"n:r:r{i}"] = {"a": float(i), "b": float(i * 10)}
        rows[f"n:f:f{i}"] = {"a": float(100 + i), "b": 0.0}
    _setup(monkeypatch, scores=scores, region_rows=rows)

    a = analyze(object(), pairs, max_per_case=2, seed=0)
    b = analyze(object(), pairs, max_per_case=2, seed=0)

    assert a == b  # seeded determinism
    assert a["TN"]["n"] == 2
    assert a["TP"]["n"] == 2
    assert a["TN"]["n"] < 5
    # sampled subset (not the first two) is determined by seed
    assert a["TN"]["mean"]["a"] != np.mean([0.0, 1.0])
    assert set(a["TN"].keys()) == {"n", "mean", "std"}
