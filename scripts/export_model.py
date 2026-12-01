"""Convert final_model.keras into model/model.joblib for the web deployment.

The joblib file holds a plain dict: an ONNX copy of the network plus everything
needed for preprocessing and Grad-CAM. Pickling the Keras object itself would
make TensorFlow a runtime dependency, which is too large for Vercel.

Run from the project root with the packages in scripts/requirements-export.txt:
    python scripts/export_model.py
"""

from pathlib import Path
import shutil
import tempfile

import cv2
import joblib
import numpy as np
import onnx
import tensorflow as tf
import tf2onnx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "final_model.keras"
TARGET = ROOT / "model" / "model.joblib"
CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltrate",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
]


def load_source():
    # The notebook's TF 2.10 wrote HDF5 under a .keras name; newer TF versions
    # choose the loader from the extension, so load it from an .h5 copy.
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "model.h5"
        shutil.copy(SOURCE, copy)
        return tf.keras.models.load_model(copy, compile=False)


def main():
    model = load_source()
    layers = [type(layer).__name__ for layer in model.layers]
    expected = ["InputLayer", "Functional", "GlobalAveragePooling2D", "Dropout", "Dense"]
    # The closed-form Grad-CAM in api/inference.py is only valid for this head.
    if layers != expected:
        raise SystemExit(f"Unsupported architecture: {layers}; expected {expected}")
    dense = model.layers[-1]
    if dense.activation is not tf.keras.activations.sigmoid or dense.units != len(CLASSES):
        raise SystemExit("Expected a sigmoid output with one unit per class")

    backbone = model.get_layer("densenet121")
    inputs = tf.keras.Input((224, 224, 3), name="image")
    features = backbone(inputs, training=False)
    x = model.layers[2](features)
    scores = dense(x)
    export = tf.keras.Model(inputs, [scores, features])

    signature = [tf.TensorSpec((None, 224, 224, 3), tf.float32, name="image")]
    proto, _ = tf2onnx.convert.from_keras(export, input_signature=signature, opset=17)
    onnx.checker.check_model(proto)
    names = [output.name for output in proto.graph.output]

    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)
    bundle = {
        "format": 1,
        "onnx": proto.SerializeToString(),
        "input_name": proto.graph.input[0].name,
        "scores_output": names[0],
        "features_output": names[1],
        "classes": CLASSES,
        "image_size": 224,
        "cam_weights": dense.get_weights()[0].astype(np.float32),  # (1024, n_classes)
        "jet_rgb": lut[:, 0, ::-1].copy(),                         # (256, 3) uint8
        "source": SOURCE.name,
    }
    TARGET.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, TARGET, compress=3)
    print(f"Wrote {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
