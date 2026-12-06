import json
from lambda_function import lambda_handler

SAMPLE_URL = (
    "https://habrastorage.org/webt/yf/_d/ok/"
    "yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
)

EXPECTED_PROBABILITY = 0.7276966571807861

print("=" * 60)
print("ML ZOOMCAMP 2026 - HOMEWORK 9")
print("AWS LAMBDA HANDLER TEST")
print("=" * 60)

event = {
    "image_url": SAMPLE_URL
}

print("\nREQUEST EVENT")
print(json.dumps(event, indent=2))

response = lambda_handler(event, None)

print("\nLAMBDA RESPONSE")
print(json.dumps(response, indent=2))

assert response["statusCode"] == 200

body = json.loads(response["body"])

probability = float(body["straight_probability"])
straight = body["straight"]

difference = abs(
    probability - EXPECTED_PROBABILITY
)

print("\nVALIDATION RESULTS")
print(f"HTTP Status Code     : {response['statusCode']}")
print(f"Straight Probability : {probability}")
print(f"Straight Hair        : {straight}")
print(f"Probability Diff     : {difference:.10f}")

assert 0.0 <= probability <= 1.0
assert isinstance(straight, bool)
assert straight is True
assert difference <= 0.02

print("\n" + "=" * 60)
print("[PASS] HTTP Status Code Test")
print("[PASS] JSON Response Test")
print("[PASS] Probability Consistency Test")
print("[PASS] Classification Test")
print("[PASS] Lambda Handler Test")
print("=" * 60)
