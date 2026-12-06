from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "hair_classifier_v1.onnx"
IMAGE_PATH = BASE_DIR / "sample.jpeg"

TARGET_SIZE = (200, 200)

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def prepare_image(image):
    image = image.convert("RGB")

    image = image.resize(
        TARGET_SIZE,
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    array = (array - MEAN) / STD

    return np.transpose(
        array,
        (2, 0, 1)
    )[None, ...]


print("=" * 60)
print("ML ZOOMCAMP 2026 - HOMEWORK 9")
print("Q4 - LOCAL MODEL INFERENCE")
print("=" * 60)

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

with Image.open(IMAGE_PATH) as image:
    tensor = prepare_image(image)

print("\nMODEL INFORMATION")
print(f"Provider    : {session.get_providers()}")
print(f"Input Name  : {session.get_inputs()[0].name}")
print(f"Output Name : {session.get_outputs()[0].name}")

print("\nINPUT TENSOR")
print(f"Shape : {tensor.shape}")
print(f"Type  : {tensor.dtype}")

prediction = session.run(
    ["output"],
    {"input": tensor}
)[0]

straight_probability = float(
    prediction[0, 0]
)

curly_probability = 1.0 - straight_probability

predicted_class = (
    "Straight"
    if straight_probability >= 0.5
    else "Curly"
)

print("\nMODEL PREDICTION")
print(f"Output Shape         : {prediction.shape}")
print(f"Straight Probability : {straight_probability}")
print(f"Curly Probability    : {curly_probability}")
print(f"Straight Percentage  : {straight_probability:.2%}")
print(f"Curly Percentage     : {curly_probability:.2%}")
print(f"Predicted Class      : {predicted_class}")

print("\n" + "=" * 60)
print(f"Q4 ANSWER: {straight_probability:.3f}")

assert prediction.shape == (1, 1)
assert 0.0 <= straight_probability <= 1.0
assert abs(straight_probability - 0.728) <= 0.02

print("[PASS] Local Model Inference Test")
print("=" * 60)
