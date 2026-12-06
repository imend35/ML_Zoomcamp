from pathlib import Path
import numpy as np
from PIL import Image

IMAGE_PATH = Path(__file__).resolve().parent / "sample.jpeg"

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

    tensor = np.transpose(
        array,
        (2, 0, 1)
    )[None, ...]

    return tensor


print("=" * 60)
print("ML ZOOMCAMP 2026 - HOMEWORK 9")
print("Q2 & Q3 - IMAGE PREPROCESSING")
print("=" * 60)

with Image.open(IMAGE_PATH) as image:

    print("\nORIGINAL IMAGE")
    print(f"Format : {image.format}")
    print(f"Mode   : {image.mode}")
    print(f"Size   : {image.size}")

    tensor = prepare_image(image)

print("\nPREPROCESSED IMAGE")
print(f"Target Size  : {TARGET_SIZE}")
print(f"Tensor Shape : {tensor.shape}")
print(f"Tensor Type  : {tensor.dtype}")

first_value = float(tensor[0, 0, 0, 0])

print(f"Raw First Value : {first_value}")

print("\n" + "=" * 60)
print(f"Q2 ANSWER: {TARGET_SIZE[0]} x {TARGET_SIZE[1]}")
print(f"Q3 ANSWER: {first_value:.3f}")

assert tensor.shape == (1, 3, 200, 200)
assert tensor.dtype == np.float32
assert abs(first_value - (-1.056)) <= 0.01

print("[PASS] Image Preprocessing Test")
print("=" * 60)
