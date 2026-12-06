from pathlib import Path
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().parent / "hair_classifier_v1.onnx"

print("=" * 60)
print("ML ZOOMCAMP 2026 - HOMEWORK 9")
print("Q1 - ONNX MODEL INSPECTION")
print("=" * 60)

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("\nExecution Providers:")
print(session.get_providers())

print("\nMODEL INPUTS")
for model_input in session.get_inputs():
    print(f"Name  : {model_input.name}")
    print(f"Shape : {model_input.shape}")
    print(f"Type  : {model_input.type}")

print("\nMODEL OUTPUTS")
for model_output in session.get_outputs():
    print(f"Name  : {model_output.name}")
    print(f"Shape : {model_output.shape}")
    print(f"Type  : {model_output.type}")

output_name = session.get_outputs()[0].name

print("\n" + "=" * 60)
print(f"Q1 ANSWER: {output_name}")

assert output_name == "output", "Unexpected output node name"

print("[PASS] ONNX Model Inspection")
print("=" * 60)
