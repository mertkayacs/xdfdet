"""EfficientNet-B4 video classifier and loading of the released checkpoints."""

import math
import tempfile
import zipfile
from pathlib import Path

import keras
import tensorflow as tf

from .config import CONFIGS, IMG_SIZE, RELEASED, SEQ_LEN

HUB_REPO = "mertkayacs/xdfdet"
WEIGHTS_FILE = "model.weights.h5"  # the weights inside every .keras archive
IMAGENET_STDDEV = (0.229, 0.224, 0.225)  # keras.applications.efficientnet.IMAGENET_STDDEV_RGB


def build_model(dropout=0.55, seq_len=SEQ_LEN, backbone_weights="imagenet"):
    """TimeDistributed EfficientNet-B4 -> average pooling -> dropout -> sigmoid per frame.

    The output is the per-frame probability that the video is real; the video score
    is the mean over frames. Keras' EfficientNet rescales and normalizes its input
    internally, and the original pipeline also fed ImageNet-normalized frames. The
    released weights were trained that way, so `video.normalize` must stay in front.
    `backbone_weights=None` builds the same architecture without the ImageNet download.
    """
    inputs = keras.layers.Input((seq_len, IMG_SIZE, IMG_SIZE, 3))
    backbone = keras.applications.EfficientNetB4(
        weights=backbone_weights, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    if backbone_weights is None:
        backbone = _with_imagenet_scaling(backbone)
    x = keras.layers.TimeDistributed(backbone)(inputs)
    x = keras.layers.TimeDistributed(keras.layers.GlobalAveragePooling2D())(x)
    x = keras.layers.TimeDistributed(keras.layers.Dropout(dropout))(x)
    outputs = keras.layers.TimeDistributed(keras.layers.Dense(
        1, activation="sigmoid", kernel_regularizer=keras.regularizers.l2(1e-3), dtype="float32"))(x)
    return keras.Model(inputs, outputs)


def _with_imagenet_scaling(backbone):
    """Add the input scaling that Keras builds only with weights="imagenet".

    With ImageNet weights, which every xdfdet checkpoint started from, Keras puts
    Rescaling(1 / sqrt(stddev)) right after the backbone's Normalization layer. The scale
    is part of the architecture, so model.weights.h5 does not hold it. The clone has that
    layer in the same place, so it computes exactly what the ImageNet build computes.
    """
    def call(layer, *args, **kwargs):
        x = layer(*args, **kwargs)
        if isinstance(layer, keras.layers.Normalization):
            x = keras.layers.Rescaling([1 / math.sqrt(s) for s in IMAGENET_STDDEV])(x)
        return x
    return keras.models.clone_model(backbone, call_function=call)


def video_loss(y_true, y_pred):
    """Binary cross-entropy on the frame-averaged prediction, matching the inference rule."""
    return keras.losses.binary_crossentropy(tf.reduce_mean(y_true, axis=1), tf.reduce_mean(y_pred, axis=1))


def load_weights(model, path):
    """Copy the weights of a .keras archive into `model`.

    A .keras file is a zip with config.json, metadata.json and model.weights.h5. Only the
    weights are read: the saved config is never deserialized, so nothing in the file can
    run as code, and Keras releases that cannot rebuild the saved config still work.
    """
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / WEIGHTS_FILE
        try:
            with zipfile.ZipFile(path) as archive:
                weights.write_bytes(archive.read(WEIGHTS_FILE))
        except zipfile.BadZipFile as err:
            raise ValueError(f"invalid ZIP archive for model checkpoint {path!s}") from err
        except KeyError as err:
            raise ValueError(f"model checkpoint {path!s} is missing {WEIGHTS_FILE}") from err
        model.load_weights(weights)
    return model


def load_model(name_or_path, mixed_precision=False):
    """Load a released configuration by name (downloaded from Hugging Face) or a local .keras file.

    The architecture comes from `build_model` (with no ImageNet download) and only the
    weights come from the file. The released files are float32. `mixed_precision=True`
    builds the model in mixed float16, the precision of the original training and test
    runs, for reproducing the reported scores on a GPU. Scores can differ slightly between
    the two.
    """
    path, kwargs = name_or_path, {}  # a local file keeps the default dropout, inactive at inference
    if name_or_path in CONFIGS:
        if name_or_path not in RELEASED:
            raise ValueError(f"no released checkpoint for {name_or_path!r}; train it with `xdfdet train`")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HUB_REPO, f"{name_or_path}.keras")
        kwargs["dropout"] = CONFIGS[name_or_path].dropout
    elif not Path(name_or_path).is_file():
        released = ", ".join(RELEASED)
        raise FileNotFoundError(
            f"model file not found: {name_or_path!s}. "
            f"Released model names: {released}"
        )
    previous_policy = keras.mixed_precision.global_policy()
    try:
        if mixed_precision:
            keras.mixed_precision.set_global_policy("mixed_float16")
        return load_weights(build_model(backbone_weights=None, **kwargs), path)
    finally:
        # The policy is process-wide: give the caller back the one they had.
        keras.mixed_precision.set_global_policy(previous_policy)


def video_score(model, frames):
    """Mean real-probability over the frames of one normalized sequence of shape (T, H, W, 3)."""
    return float(model.predict(frames[None], verbose=0).mean())


def frame_probabilities(model, frames):
    """Real-probability of each frame of one normalized sequence of shape (T, H, W, 3), in input order.

    `video_score` is the mean of these values.
    """
    return model.predict(frames[None], verbose=0).reshape(-1)
