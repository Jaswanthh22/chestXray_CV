"""Model loading, prediction and Grad-CAM without TensorFlow or OpenCV."""

import base64
from functools import lru_cache
import io
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.joblib"
FORMATS = ("PNG", "JPEG", "BMP", "TIFF")
MAX_PIXELS = 40_000_000


class InvalidImage(ValueError):
    """The upload cannot be used as an X-ray image."""


@lru_cache(maxsize=1)
def load_model():
    """Load once per warm function instance."""
    bundle = joblib.load(MODEL_PATH)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        bundle.pop("onnx"), options, providers=["CPUExecutionProvider"]
    )
    return bundle, session


def read_image(data):
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as source:
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage("The image dimensions are too large.")
            # Pillow clips rather than rescales these modes, which would feed
            # the model a blown-out image and return meaningless scores.
            if source.mode.startswith("I") or source.mode == "F":
                raise InvalidImage("16-bit images are not supported. Convert to 8-bit first.")
            return source.convert("RGB")
    except InvalidImage:
        raise
    except Exception as exc:  # Pillow raises many types for malformed files
        raise InvalidImage("Could not read this file. Use PNG, JPEG, BMP or TIFF.") from exc


def resize_bilinear(values, size):
    """Upsample a 2-D map using half-pixel centres, as cv2.resize does."""
    def axis(length):
        pos = (np.arange(size) + 0.5) * length / size - 0.5
        low = np.floor(pos).astype(int)
        return np.clip(low, 0, length - 1), np.clip(low + 1, 0, length - 1), pos - low

    y0, y1, fy = axis(values.shape[0])
    x0, x1, fx = axis(values.shape[1])
    rows = values[y0] * (1 - fy)[:, None] + values[y1] * fy[:, None]
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx


def gradcam(features, weights):
    """Grad-CAM for one class.

    The head is global average pooling, then a sigmoid dense layer, so the
    gradient for class c is s(1-s) * w_c / (h*w) at every position. The positive
    scalar cancels on normalisation, leaving the dense weights.
    """
    cam = np.maximum(features @ weights, 0)
    return cam / (cam.max() + 1e-8)


def png_data_url(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def analyze(data):
    image = read_image(data)
    bundle, session = load_model()
    size = bundle["image_size"]
    # Same preprocessing as training: RGB, 224x224, scaled to [0, 1].
    base = np.asarray(image.resize((size, size)), dtype=np.uint8)
    batch = base[None].astype(np.float32) / 255.0
    scores, features = session.run(
        [bundle["scores_output"], bundle["features_output"]], {bundle["input_name"]: batch}
    )
    scores = scores[0]
    index = int(np.argmax(scores))

    heatmap = resize_bilinear(gradcam(features[0], bundle["cam_weights"][:, index]), size)
    color = bundle["jet_rgb"][(heatmap * 255).astype(np.uint8)]
    overlay = np.clip(base * 0.6 + color * 0.4, 0, 255).astype(np.uint8)

    return {
        "top_finding": bundle["classes"][index],
        "scores": [
            {"name": name, "score": float(score)}
            for name, score in zip(bundle["classes"], scores)
        ],
        "image": png_data_url(base),
        "overlay": png_data_url(overlay),
    }
