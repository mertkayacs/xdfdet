"""Command line: xdfdet {predict, crop, train, evaluate, analyze}."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from .config import CONFIGS, CROP_FRAMES, RELEASED
from .video import VideoNotFound

DEFAULT_MODEL = "aug-cutout-black"


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"must be a positive whole number, got {text!r}"
        )
    return value


def _splits(args):
    import inspect

    from .data import pair_videos, split_pairs

    root = Path(args.data).resolve()
    if not root.exists():
        sys.exit(f"error: --data folder {root} does not exist.")
    if not root.is_dir():
        sys.exit(
            f"error: --data {root} is a file, not a folder produced by `xdfdet crop`."
        )

    pairs = pair_videos(root)
    if not pairs:
        found = sorted(
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
        )
        seen = (
            ", ".join(found[:5]) + (", ..." if len(found) > 5 else "")
            if found
            else "no files"
        )
        sys.exit(
            f"error: found no real/fake video pairs in {root} (it holds {seen}).\n"
            f"{inspect.getdoc(pair_videos)}"
        )

    return split_pairs(pairs, seed=args.seed)


def _predict_video(video, model_name, gradcam, get_model):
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
    score = video_score(model, seq)

    out = {
        "video": str(video),
        "model": model_name,
        "real_probability": round(score, 4),
        "verdict": "real" if score >= 0.5 else "fake",
    }

    if gradcam:
        import cv2

        cam = video_gradcam(model, seq)
        mid = frames[len(frames) // 2]
        out_path = Path(gradcam)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(
            str(out_path),
            cv2.cvtColor(overlay(mid, cam), cv2.COLOR_RGB2BGR),
        ):
            raise ValueError(f"could not write Grad-CAM overlay to {out_path}")

        points = landmarks(mid)
        if points is not None:
            out["regions"] = {
                k: round(v, 1) for k, v in region_scores(cam, points).items()
            }

        out["gradcam"] = str(out_path)

    return out


def _prediction_output(path, videos):
    if path is None:
        return nullcontext(sys.stdout)

    target = Path(path)
    if target.exists() and any(
        Path(v).is_file() and target.samefile(v) for v in videos
    ):
        raise ValueError("--out must not overwrite an input video")

    target.parent.mkdir(parents=True, exist_ok=True)
    return target.open("w", encoding="utf-8")


def cmd_predict(args):
    from .model import load_model

    paths = [Path(name) for name in args.video]

    if len(paths) == 1 and not paths[0].is_dir():
        result = _predict_video(
            args.video[0],
            args.model,
            args.gradcam,
            lambda: load_model(args.model),
        )
        with _prediction_output(args.out, paths) as output:
            print(json.dumps(result, indent=2), file=output)
        return

    extensions = {".mp4", ".mov", ".avi", ".mkv"}
    videos = []

    for name, path in zip(args.video, paths):
        if path.is_dir():
            videos.extend(
                str(p)
                for p in sorted(path.rglob("*"), key=lambda p: p.as_posix())
                if p.is_file() and p.suffix.lower() in extensions
            )
        else:
            videos.append(name)

    if not videos:
        raise ValueError("no videos found in the supplied directories")

    gradcam_dir = Path(args.gradcam) if args.gradcam else None
    if gradcam_dir is not None:
        if gradcam_dir.exists() and not gradcam_dir.is_dir():
            raise ValueError("--gradcam must be a directory for batch prediction")
        gradcam_dir.mkdir(parents=True, exist_ok=True)

    import cv2
    from tensorflow.errors import OpError

    model = load_model(args.model)
    failed = False

    with _prediction_output(args.out, videos) as output:
        for i, name in enumerate(videos, 1):
            gradcam = (
                gradcam_dir / f"{i:04d}-{Path(name).name}.png" if gradcam_dir else None
            )

            try:
                result = _predict_video(name, args.model, gradcam, lambda: model)
            except (
                OSError,
                ValueError,
                RuntimeError,
                cv2.error,
                OpError,
            ) as err:
                # An input or inference failure must not stop remaining predictions.
                result = {
                    "video": name,
                    "model": args.model,
                    "error": str(err),
                }
                failed = True

            print(json.dumps(result), file=output, flush=True)

    if failed:
        raise SystemExit(1)


def cmd_crop(args):
    src, dst = Path(args.src), Path(args.dst)

    if not src.is_dir():
        raise SystemExit(f"crop: source is not an existing directory: {src}")

    from .video import crop_faces, write_video

    videos = sorted(src.rglob("*.mp4"))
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
            write_video(
                crop_faces(path, frames=args.frames),
                target,
            )
        except (OSError, ValueError, RuntimeError) as err:
            failed += 1
            print(f"skip: {err}", file=sys.stderr)
        else:
            written += 1

        print(
            f"[{i}/{len(videos)}] {path.relative_to(src)}",
            file=sys.stderr,
        )

    print(
        f"crop: {written} written, "
        f"{already_present} already present, "
        f"{failed} failed.",
        file=sys.stderr,
    )


def cmd_train(args):
    from .train import train

    train_pairs, val_pairs, _ = _splits(args)
    train(args.config, train_pairs, val_pairs, args.out)


def cmd_evaluate(args):
    from .evaluate import metrics, score_pairs
    from .model import load_model

    *_, test = _splits(args)
    labels, scores = score_pairs(
        load_model(
            args.model,
            mixed_precision=args.mixed_precision,
        ),
        test,
    )

    print(
        json.dumps(
            {k: round(float(v), 4) for k, v in metrics(labels, scores).items()},
            indent=2,
        )
    )


def cmd_analyze(args):
    from .explain import analyze, spread_across_regions
    from .model import load_model

    *_, test = _splits(args)
    result = analyze(
        load_model(args.model),
        test,
        max_per_case=args.max_per_case,
    )
    result["spread_across_regions"] = spread_across_regions(result)

    text = json.dumps(result, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    else:
        print(text)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="xdfdet",
        description=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)
    models = f"a released name ({', '.join(RELEASED)}) or a .keras file"

    s = sub.add_parser(
        "predict",
        help="score videos and optionally save Grad-CAM overlays",
    )
    s.add_argument(
        "video",
        nargs="+",
        help="video paths or directories",
    )
    s.add_argument("--model", default=DEFAULT_MODEL, help=models)
    s.add_argument(
        "--gradcam",
        metavar="PATH",
        help="PNG for one video; directory for a batch",
    )
    s.add_argument(
        "--out",
        metavar="PATH",
        help="write JSON for one video or JSON Lines for a batch instead of stdout",
    )
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser(
        "crop",
        help=(
            f"MTCNN face crops ({CROP_FRAMES} frames by default, "
            "224x224) for a video tree"
        ),
    )
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument(
        "--frames",
        type=_positive_int,
        default=CROP_FRAMES,
        metavar="N",
        help=(
            "frames to keep per video (default: %(default)s). "
            f"The reported scores use {CROP_FRAMES}-frame crops, "
            "which training and evaluation sample from"
        ),
    )
    s.set_defaults(func=cmd_crop)

    for name, func, help_text in (
        ("train", cmd_train, "train one configuration"),
        (
            "evaluate",
            cmd_evaluate,
            "AUC, F1, Brier, LogLoss on the test split",
        ),
        (
            "analyze",
            cmd_analyze,
            "Grad-CAM region analysis on the test split",
        ),
    ):
        s = sub.add_parser(name, help=help_text)
        s.add_argument(
            "--data",
            required=True,
            help="folder produced by `xdfdet crop`",
        )
        s.add_argument(
            "--seed",
            type=int,
            default=42,
            help="split seed",
        )
        s.set_defaults(func=func)

        if name == "train":
            s.add_argument(
                "--config",
                required=True,
                choices=list(CONFIGS),
            )
            s.add_argument(
                "--out",
                required=True,
                help="output .keras path",
            )
        else:
            s.add_argument(
                "--model",
                default=DEFAULT_MODEL,
                help=models,
            )

        if name == "evaluate":
            s.add_argument(
                "--mixed-precision",
                action="store_true",
                help="run in mixed float16 like the original runs (GPU)",
            )

        if name == "analyze":
            s.add_argument("--max-per-case", type=int, default=50)
            s.add_argument(
                "--out",
                help="write JSON here instead of stdout",
            )

    args = p.parse_args(argv)

    try:
        args.func(args)
    except VideoNotFound as err:
        print(
            f"{args.command}: video not found: {err.path}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except FileNotFoundError as err:
        print(f"{args.command}: {err}", file=sys.stderr)
        raise SystemExit(1)
    except ValueError as err:
        print(f"{args.command}: {err}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
