"""Command line: xdfdet {predict, crop, train, evaluate, analyze}."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from . import __version__
from .config import CONFIGS, CROP_FRAMES, RELEASED
from .data import VIDEO_EXTENSIONS, is_video
from .video import VideoNotFound

DEFAULT_MODEL = "aug-cutout-black"


def _video_files(directory):
    files = (p for p in directory.rglob("*") if is_video(p))
    return sorted(files, key=lambda p: p.as_posix())


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive whole number, got {text!r}")
    return value


def _threshold(text):
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not 0.0 <= value <= 1.0:  # also rejects nan and infinities
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text!r}")
    return value


def _add_threshold(parser, help_text):
    parser.add_argument("--threshold", type=_threshold, default=0.5, metavar="FLOAT",
                        help=f"{help_text} (default: %(default)s)")


def _splits(args):
    import inspect

    from .data import pair_videos, split_pairs
    root = Path(args.data).resolve()
    if not root.exists():
        sys.exit(f"error: --data folder {root} does not exist.")
    if not root.is_dir():
        sys.exit(f"error: --data {root} is a file, not a folder produced by `xdfdet crop`.")
    pairs = pair_videos(root)
    if not pairs:
        found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        seen = ", ".join(found[:5]) + (", ..." if len(found) > 5 else "") if found else "no files"
        sys.exit(f"error: found no real/fake video pairs in {root} (it holds {seen}).\n"
                 f"{inspect.getdoc(pair_videos)}")
    return split_pairs(pairs, seed=args.seed)


def _predict_video(video, model_name, gradcam, get_model, frame_scores=False,
                   gradcam_target="auto", threshold=0.5):
    import numpy as np

    from .explain import overlay, region_scores, video_gradcam
    from .landmarks import landmarks
    from .model import video_score
    from .video import crop_faces, frame_indices, normalize

    if not Path(video).exists():
        raise VideoNotFound(video)
    crops = crop_faces(video)
    frames = [crops[i] for i in frame_indices(len(crops))]
    seq = np.stack([normalize(f) for f in frames])
    model = get_model()
    if frame_scores:
        from .model import frame_probabilities
        probs = frame_probabilities(model, seq)
        score = float(probs.mean())
    else:
        score = video_score(model, seq)
    out = {"video": str(video), "model": model_name, "real_probability": round(score, 4),
           "verdict": "real" if score >= threshold else "fake"}
    if frame_scores:
        out["frame_probabilities"] = [round(float(p), 4) for p in probs]
    if gradcam:
        import cv2
        cam = video_gradcam(model, seq, target=gradcam_target)
        mid = frames[len(frames) // 2]
        out_path = Path(gradcam)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), cv2.cvtColor(overlay(mid, cam), cv2.COLOR_RGB2BGR)):
            raise ValueError(f"could not write Grad-CAM overlay to {out_path}")
        points = landmarks(mid)
        if points is not None:
            out["regions"] = {k: round(v, 1) for k, v in region_scores(cam, points).items()}
        out["gradcam"] = str(out_path)
    return out


def _check_overlay_paths(path, overlays):
    if path is None:
        return
    target = Path(path).resolve()
    exists = target.exists()
    for overlay in overlays:
        if target == overlay.resolve() or (exists and overlay.exists() and target.samefile(overlay)):
            raise ValueError("--out must not overwrite a --gradcam image")


def _prediction_output(path, videos):
    if path is None:
        return nullcontext(sys.stdout)
    target = Path(path)
    if target.exists() and any(Path(v).is_file() and target.samefile(v) for v in videos):
        raise ValueError("--out must not overwrite an input video")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.open("w", encoding="utf-8")


def cmd_predict(args):
    import cv2
    from tensorflow.errors import OpError

    from .model import load_model

    paths = [Path(name) for name in args.video]
    if len(paths) == 1 and not paths[0].is_dir():
        if args.gradcam:
            _check_overlay_paths(args.out, [Path(args.gradcam)])
        try:
            result = _predict_video(args.video[0], args.model, args.gradcam,
                                    lambda: load_model(args.model), args.frame_scores,
                                    args.gradcam_target or "auto", args.threshold)
        except (RuntimeError, cv2.error, OpError) as err:
            print(f"predict: {err}", file=sys.stderr)
            raise SystemExit(1)
        with _prediction_output(args.out, paths) as output:
            print(json.dumps(result, indent=2), file=output)
        return

    videos = []
    for name, path in zip(args.video, paths):
        if path.is_dir():
            videos.extend(str(p) for p in _video_files(path))
        else:
            videos.append(name)
    seen = set()
    unique_videos = []
    for name in videos:
        key = os.path.normcase(os.path.abspath(name))
        if key not in seen:
            seen.add(key)
            unique_videos.append(name)
    videos = unique_videos
    if not videos:
        raise ValueError("no videos found in the supplied directories")

    overlays = []
    gradcam_dir = Path(args.gradcam) if args.gradcam else None
    if gradcam_dir is not None:
        if gradcam_dir.exists() and not gradcam_dir.is_dir():
            raise ValueError("--gradcam must be a directory for batch prediction")
        overlays = [gradcam_dir / f"{i:04d}-{Path(name).name}.png" for i, name in enumerate(videos, 1)]
        _check_overlay_paths(args.out, overlays)
        gradcam_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model)
    failed = False
    with _prediction_output(args.out, videos) as output:
        for i, name in enumerate(videos):
            gradcam = overlays[i] if overlays else None
            try:
                result = _predict_video(name, args.model, gradcam, lambda: model, args.frame_scores,
                                        args.gradcam_target or "auto", args.threshold)
            except (OSError, ValueError, RuntimeError, cv2.error, OpError) as err:
                # An input or inference failure must not stop the remaining predictions.
                result = {"video": name, "model": args.model, "error": str(err)}
                failed = True
            print(json.dumps(result), file=output, flush=True)
    if failed:
        raise SystemExit(1)


def cmd_crop(args):
    src, dst = Path(args.src), Path(args.dst)
    if not src.is_dir():
        raise SystemExit(f"crop: source is not an existing directory: {src}")
    from .video import crop_faces, write_video
    videos = _video_files(src)
    written = 0
    already_present = 0
    failed = 0
    for i, path in enumerate(videos, 1):
        target = dst / path.relative_to(src)
        if target.exists():
            already_present += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            write_video(crop_faces(path, frames=args.frames), target)
        except ValueError as err:
            failed += 1
            print(f"skip: {err}", file=sys.stderr)
        else:
            written += 1
        print(f"[{i}/{len(videos)}] {path.relative_to(src)}", file=sys.stderr)
    if videos:
        print(
            f"crop: {written} written, "
            f"{already_present} already present, "
            f"{failed} failed.",
            file=sys.stderr,
        )


def cmd_train(args):
    from .train import train
    train_pairs, val_pairs, _ = _splits(args)
    # Create the output folder before the fit, not after it: a missing
    # parent would otherwise only fail when the finished model is saved.
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    train(args.config, train_pairs, val_pairs, args.out)


def cmd_evaluate(args):
    from .evaluate import metrics, score_pairs
    from .model import load_model
    *_, test = _splits(args)
    labels, scores = score_pairs(load_model(args.model, mixed_precision=args.mixed_precision), test)
    result = {k: round(float(v), 4) for k, v in metrics(labels, scores, threshold=args.threshold).items()}
    if args.format == "csv":
        import csv
        writer = csv.DictWriter(sys.stdout, fieldnames=list(result), lineterminator="\n")
        writer.writeheader()
        writer.writerow(result)
    else:
        print(json.dumps(result, indent=2))


def cmd_analyze(args):
    from .explain import analyze, spread_across_regions
    from .model import load_model
    *_, test = _splits(args)
    result = analyze(load_model(args.model), test, max_per_case=args.max_per_case, threshold=args.threshold)
    result["spread_across_regions"] = spread_across_regions(result)
    text = json.dumps(result, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    else:
        print(text)


def main(argv=None):
    p = argparse.ArgumentParser(prog="xdfdet", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    models = f"a released name ({', '.join(RELEASED)}) or a .keras file"

    s = sub.add_parser("predict", help="score videos and optionally save Grad-CAM overlays")
    s.add_argument("video", nargs="+", help="video paths or directories")
    s.add_argument("--model", default=DEFAULT_MODEL, help=models)
    s.add_argument("--gradcam", metavar="PATH", help="PNG for one video; directory for a batch")
    s.add_argument("--gradcam-target", choices=("auto", "real", "fake"), default=None,
                   help="class explained by Grad-CAM (requires --gradcam; default: auto)")
    s.add_argument("--out", metavar="PATH", help="write JSON for one video or JSON Lines for a batch instead of stdout")
    _add_threshold(s, "real-probability cutoff for the verdict: real at or above it")
    s.add_argument("--frame-scores", action="store_true",
                   help="add frame_probabilities, the real-probability of each sampled frame in order")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("crop", help=f"MTCNN face crops ({CROP_FRAMES} frames by default, 224x224) for a video tree")
    s.add_argument("src", help=f"search recursively for {', '.join(VIDEO_EXTENSIONS)} (case-insensitive)")
    s.add_argument("dst")
    s.add_argument("--frames", type=_positive_int, default=CROP_FRAMES, metavar="N",
                   help="frames to keep per video (default: %(default)s). The reported scores use "
                        f"{CROP_FRAMES}-frame crops, which training and evaluation sample from")
    s.set_defaults(func=cmd_crop)

    for name, func, text in (("train", cmd_train, "train one configuration"),
                             ("evaluate", cmd_evaluate, "AUC, F1, Brier, LogLoss on the test split"),
                             ("analyze", cmd_analyze, "Grad-CAM region analysis on the test split")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--data", required=True, help="folder produced by `xdfdet crop`")
        s.add_argument("--seed", type=int, default=42, help="split seed")
        s.set_defaults(func=func)
        if name == "train":
            s.add_argument("--config", required=True, choices=list(CONFIGS))
            s.add_argument("--out", required=True, help="output .keras path")
        else:
            s.add_argument("--model", default=DEFAULT_MODEL, help=models)
        if name == "evaluate":
            s.add_argument("--format", choices=("json", "csv"), default="json",
                           help="print metrics as JSON (default) or CSV with a header")
            s.add_argument("--mixed-precision", action="store_true",
                           help="run in mixed float16 like the original runs (GPU)")
            _add_threshold(s, "real-probability cutoff for F1 and accuracy: predicted real above it")
        if name == "analyze":
            s.add_argument("--max-per-case", type=int, default=50)
            s.add_argument("--out", help="write JSON here instead of stdout")
            _add_threshold(s, "real-probability cutoff for the outcome buckets: predicted fake below it")

    args = p.parse_args(argv)
    if args.command == "predict" and args.gradcam_target is not None and not args.gradcam:
        p.error("--gradcam-target requires --gradcam")
    try:
        args.func(args)
    except VideoNotFound as err:
        print(f"{args.command}: video not found: {err.path}", file=sys.stderr)
        raise SystemExit(1)
    except (OSError, ValueError) as err:
        print(f"{args.command}: {err}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
