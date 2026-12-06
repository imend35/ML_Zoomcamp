# ML Zoomcamp 2026 – Homework 9
## Serverless Deep Learning with ONNX, Docker and AWS Lambda

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-1.23.2-005CED)
![Docker](https://img.shields.io/badge/Docker-29.1.3-2496ED?logo=docker&logoColor=white)
![AWS Lambda](https://img.shields.io/badge/AWS-Lambda-FF9900?logo=awslambda&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3.3-013243?logo=numpy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-11.3.0-blue)
![Tests](https://img.shields.io/badge/Validation-All_Tests_Passed-brightgreen)
![Homework](https://img.shields.io/badge/Homework-6%2F6_Verified-brightgreen)

## 1. Project Overview

This project was developed as part of Homework 9 of the
Machine Learning Zoomcamp 2026 program organized by DataTalks.Club.

The objective is to package a pretrained deep learning model
into an AWS Lambda-compatible Docker container and expose its
inference functionality through a JSON-based request interface.

The application classifies hair images and returns the
probability of straight hair.

The pretrained ONNX model was provided by the course.
No additional model training or fine-tuning was performed.

The complete inference pipeline was implemented, executed,
and validated in a local development environment.

## 2. Project Objectives

- Inspect a pretrained ONNX model.
- Validate reference assets using SHA-256 checksums.
- Implement image preprocessing with Pillow and NumPy.
- Execute local inference using ONNX Runtime.
- Validate an AWS Lambda-compatible inference handler.
- Package the application and model assets using Docker.
- Execute inference through the Lambda Runtime Interface Emulator.
- Verify prediction consistency across execution environments.
- Document a reproducible serverless inference workflow.

## 3. Technology Stack

| Technology | Version / Configuration |
|---|---|
| Python | 3.13.11 |
| ONNX Runtime | 1.23.2 |
| NumPy | 2.3.3 |
| Pillow | 11.3.0 |
| Docker Engine | 29.1.3 |
| Docker Compose | 5.0.1 |
| Docker Desktop | 4.57.0 |
| AWS Lambda Base Image | Python 3.13 |
| Container Architecture | Linux / AMD64 |
| Execution Provider | CPUExecutionProvider |
| Development Environment | Windows / PowerShell / WSL 2 |
| Version Control | Git and GitHub |

## 4. Solution Architecture

```mermaid
flowchart TD
    A[Client Application] --> B[HTTP POST Request]
    B --> C[Localhost Port 9000]

    subgraph Docker["Docker Container - Linux AMD64"]
        D[AWS Lambda Runtime Interface Emulator]
        E[Lambda Handler]
        F[Image Download]
        G[RGB Conversion]
        H[Resize to 200 x 200]
        I[Pixel Scaling and Normalization]
        J[Tensor Transformation]
        K[ONNX Runtime Inference]
        L[Hair Classification]

        D --> E
        E --> F
        F --> G
        G --> H
        H --> I
        I --> J
        J --> K
        K --> L
    end

    C --> D
    L --> M[JSON Response]
    M --> N[Straight Hair Probability]

    style D fill:#FF9900,color:#000
    style K fill:#005CED,color:#fff
    style L fill:#16a34a,color:#fff
    style M fill:#16a34a,color:#fff
```

## 5. Repository Structure

```text
Homework9/
|
|-- .dockerignore
|-- .gitignore
|-- Dockerfile
|-- README.md
|-- asset_manifest.json
|-- lambda_function.py
|-- q1_model_inspection.py
|-- q2_q3_image_preprocessing.py
|-- q4_local_inference.py
|-- requirements.txt
|-- requirements-lambda.txt
|-- smoke_test.py
|-- test_lambda_handler.py
|
|-- results/
    |-- final_validation_report.txt
    |-- lambda_response.json
```

The pretrained model files and reference image are intentionally
excluded from version control. They can be downloaded using the
instructions below.

## 6. Environment Setup

Clone the repository:

```powershell
git clone https://github.com/imend35/ML_Zoomcamp.git

Set-Location ML_Zoomcamp/Homework/Homework9
```

Create a Python virtual environment:

```powershell
py -3.13 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip check
```

## 7. Download Reference Assets

```powershell
$PREFIX = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"

curl.exe -fL -o hair_classifier_v1.onnx.data "$PREFIX/hair_classifier_v1.onnx.data"

curl.exe -fL -o hair_classifier_v1.onnx "$PREFIX/hair_classifier_v1.onnx"

curl.exe -fL -o sample.jpeg "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
```

The ONNX model and its external data file must remain in the
same directory with their original filenames.

## 8. Reference Asset Integrity

All reference assets were verified against the official
SHA-256 checksums provided in `asset_manifest.json`.

```powershell
$manifest = Get-Content .\asset_manifest.json -Raw |
    ConvertFrom-Json

$assets = @{
    "hair_classifier_v1.onnx" = $manifest.model.sha256
    "hair_classifier_v1.onnx.data" = $manifest.external_data.sha256
    "sample.jpeg" = $manifest.sample_image.sha256
}

foreach ($file in $assets.Keys) {
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash

    if ($actual -ne $assets[$file]) {
        throw "SHA-256 validation failed: $file"
    }

    Write-Host "[PASS] $file"
}
```

| Reference Asset | File Size | Integrity |
|---|---:|---|
| hair_classifier_v1.onnx | 10,337 bytes | PASS |
| hair_classifier_v1.onnx.data | 80,355,328 bytes | PASS |
| sample.jpeg | 398,272 bytes | PASS |

## 9. ONNX Model Inspection

Run:

```powershell
python q1_model_inspection.py
```

| Parameter | Value |
|---|---|
| Input Name | input |
| Input Shape | (batch, 3, 200, 200) |
| Input Data Type | float32 |
| Output Name | output |
| Output Shape | (batch, 1) |
| Output Data Type | float32 |
| Output Semantics | Probability of straight hair |
| Execution Provider | CPUExecutionProvider |

## 10. Image Preprocessing

The preprocessing pipeline follows the reference model
requirements.

| Step | Transformation |
|---|---|
| 1 | Convert image to RGB |
| 2 | Resize to 200 x 200 using bilinear interpolation |
| 3 | Convert pixels to float32 |
| 4 | Scale pixel values to the range [0, 1] |
| 5 | Apply ImageNet normalization |
| 6 | Transform HWC layout to CHW |
| 7 | Add batch dimension |

Normalization parameters:

```python
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
```

Run:

```powershell
python q2_q3_image_preprocessing.py
```

Results:

| Parameter | Value |
|---|---|
| Original Image Size | 1024 x 1024 |
| Original Image Format | JPEG |
| Target Image Size | 200 x 200 |
| Tensor Shape | (1, 3, 200, 200) |
| Tensor Data Type | float32 |
| First Tensor Value | -1.0561692714691162 |

## 11. Local Model Inference

Run:

```powershell
python q4_local_inference.py
```

### Prediction Results

| Metric | Value |
|---|---:|
| Straight Hair Probability | 0.7276966571807861 |
| Curly Hair Probability (Complement) | 0.27230334281921387 |
| Straight Hair Percentage | 72.77% |
| Curly Hair Percentage | 27.23% |
| Classification Threshold | 0.50 |
| Predicted Class | Straight |

The model returned a straight hair probability of approximately
72.77 percent for the reference image.

## 12. AWS Lambda Handler

The reference Lambda handler accepts an image URL, downloads
the image, performs preprocessing, executes ONNX inference,
and returns a JSON response.

Example request:

```json
{
  "image_url": "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
}
```

Example response body:

```json
{
  "straight_probability": 0.727697,
  "straight": true
}
```

Run the official smoke test:

```powershell
python smoke_test.py
```

Run the additional handler validation test:

```powershell
python test_lambda_handler.py
```

Both tests completed successfully.

## 13. Docker Containerization

The application uses the official AWS Lambda Python 3.13
base image, pinned to a specific SHA-256 digest for
reproducibility.

Build the Docker image:

```powershell
docker build -t mlzoomcamp-2026-serverless .
```

### Docker Build Results

| Metric | Value |
|---|---|
| Image Name | mlzoomcamp-2026-serverless |
| Image Tag | latest |
| Operating System | Linux |
| Architecture | AMD64 |
| Build Duration | 140.4 seconds |
| Disk Usage | 1.25 GB |
| Content Size | 344 MB |
| Entrypoint | /lambda-entrypoint.sh |
| Handler | lambda_function.lambda_handler |
| Build Status | PASS |

## 14. Local Lambda Container Execution

Start the container:

```powershell
docker run -d --name homework9-lambda -p 127.0.0.1:9000:8080 mlzoomcamp-2026-serverless
```

Check the container status:

```powershell
docker ps --filter "name=homework9-lambda"

docker logs homework9-lambda

Test-NetConnection -ComputerName 127.0.0.1 -Port 9000
```

The container port is exposed only through the local loopback
interface to avoid unnecessary external network access.

## 15. HTTP Inference Test

Send a request to the local Lambda Runtime Interface Emulator:

```powershell
$payload = @{
    image_url = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
} | ConvertTo-Json -Compress

$response = Invoke-RestMethod `
    -Uri "http://127.0.0.1:9000/2015-03-31/functions/function/invocations" `
    -Method Post `
    -ContentType "application/json" `
    -Body $payload `
    -TimeoutSec 120

$response | ConvertTo-Json -Depth 10
```

Actual response:

```json
{
  "statusCode": 200,
  "headers": {
    "Content-Type": "application/json"
  },
  "body": "{\"straight_probability\": 0.727697, \"straight\": true}"
}
```

Stop and remove the container after testing:

```powershell
docker stop homework9-lambda

docker rm homework9-lambda
```

## 16. Cross-Environment Model Consistency

The prediction was validated across three execution
environments.

| Execution Environment | Straight Hair Probability | Status |
|---|---:|---|
| Local ONNX Runtime | 0.7276966571807861 | PASS |
| Direct Lambda Handler | 0.727697 | PASS |
| Docker Lambda Container | 0.727697 | PASS |

The absolute difference between the local model prediction
and the Docker container prediction was:

```text
0.0000003428
```

The difference is attributable to the six-decimal rounding
performed by the Lambda handler.

All environments produced consistent classification results.

## 17. Homework Answers

| Question | Answer | Validation |
|---|---|---|
| Q1 - Output Node Name | output | PASS |
| Q2 - Target Image Size | 200 x 200 | PASS |
| Q3 - First Tensor Value | -1.056 | PASS |
| Q4 - Local Inference Probability | 0.728 | PASS |
| Q5 - Docker Base Image | public.ecr.aws/lambda/python:3.13 | PASS |
| Q6 - Container Inference Probability | 0.728 | PASS |

All six answers were verified using actual execution results.

## 18. Test and Validation Summary

| Test | Status |
|---|---|
| Environment Setup | PASS |
| Reference Asset Download | PASS |
| SHA-256 Integrity Verification | PASS |
| Dependency Installation | PASS |
| ONNX Model Inspection | PASS |
| Image Preprocessing | PASS |
| Local Model Inference | PASS |
| Official Smoke Test | PASS |
| Lambda Handler Test | PASS |
| Docker Image Build | PASS |
| Docker Container Execution | PASS |
| Docker Lambda Inference | PASS |
| Q4 and Q6 Consistency Test | PASS |

**Final Status: All Technical Tests Passed**

## 19. Key Learnings

- ONNX-based deep learning model inference.
- Reproducible image preprocessing pipelines.
- Reference asset integrity validation.
- AWS Lambda-compatible application packaging.
- Docker image creation and container lifecycle management.
- Local serverless inference using HTTP requests.
- Cross-environment prediction consistency testing.
- Dependency pinning and reproducible development workflows.
- Troubleshooting Docker and WSL-based development environments.
- Technical documentation and project reproducibility.

## 20. Deployment Scope and Limitations

This project demonstrates a locally tested,
AWS Lambda-compatible serverless inference application.

The Docker container was executed using the local Lambda
Runtime Interface Emulator.

No AWS cloud resources were provisioned, and no live AWS
Lambda deployment was performed.

The application uses a course-provided pretrained model
and a reference image for educational validation.

Production deployment would require additional security
controls, URL validation, error handling, monitoring,
access management, and operational testing.

## 21. References and Acknowledgements

- [DataTalks.Club](https://datatalks.club/)
- [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Docker Documentation](https://docs.docker.com/)
- [AWS Lambda Documentation](https://docs.aws.amazon.com/lambda/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pillow Documentation](https://pillow.readthedocs.io/)

Special thanks to Alexey Grigorev and the DataTalks.Club
community for the course materials, reference model,
and practical learning experience.

## 22. Author

**Esila Nur Demirci**

AI & Data Analytics Specialist

- [GitHub](https://github.com/imend35)

Machine Learning Zoomcamp 2026

---

**From local ONNX inference to containerized serverless
deep learning — fully validated.**

#MLZoomcamp #MachineLearning #DeepLearning #ONNX
#Docker #AWSLambda #Serverless #MLOps #DataTalksClub
