<div align="center">

# 🏭 Industrial AI Copilot

**End-to-End Industrial AI · Data Engineering · MLOps**

*Predict · Optimize · Inspect · Retrieve · Manage*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![CPU](https://img.shields.io/badge/Local%20ML-CPU-475569?style=for-the-badge)

![Databricks](https://img.shields.io/badge/Databricks-FF3621?style=flat-square&logo=databricks&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=flat-square&logo=apachespark&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-3.5%20Flash--Lite-4285F4?style=flat-square&logo=googlegemini&logoColor=white)
![S3 Mock](https://img.shields.io/badge/S3-Local%20Mock-569A31?style=flat-square)

[Overview](#overview) · [Architecture](#system-architecture) · [Results](#experimental-results) · [Quick Start](#quick-start)

</div>

---
## 🎬 Demo Video

<div align="center">

[![Watch Demo](https://img.shields.io/badge/YouTube-WATCH_DEMO-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtube.com/shorts/nCBlK2dyYlQ)

Explore all six modules of Industrial AI Copilot in action.

</div>

---

## Overview

Industrial AI Copilot is a CPU-oriented industrial AI prototype that brings predictive maintenance, constrained process optimization, image-level defect classification, document-based question answering, and cloud data workflows into a unified Streamlit dashboard.

<div align="center">

| **98.70%** | **91.82%** | **10,000** | **6** |
| :---: | :---: | :---: | :---: |
| Failure prediction accuracy | Vision accuracy | Processed records | Dashboard modules |

</div>

## Core Capabilities

| Module | Implementation | Key output |
| :--- | :--- | :--- |
| ⚙️ **Process Optimization** | XGBoost, constrained grid search | Predicted failure risk and feasible operating recommendations |
| 🔍 **Vision AI** | HOG, LinearSVC | Normal / defective image classification |
| 💬 **Knowledge Assistant** | Gemini, PyMuPDF, FastEmbed, ChromaDB | Document-grounded answers with source references |
| 📊 **MLOps** | MLflow, SQLite, Unity Catalog | Experiment tracking, evaluation metrics and model registry |
| 🗄️ **Data Engineering** | Databricks, PySpark, Delta Lake | Medallion pipeline, batch inference and SQL retrieval |
| ☁️ **Cloud Storage** | Boto3, Moto (S3 mock) | Object versioning and SHA-256 integrity checks |

## 🏗️ System Architecture

```mermaid
---
config:
  flowchart:
    nodeSpacing: 15
    rankSpacing: 20
    diagramPadding: 5
  themeVariables:
    fontSize: 12px
---
flowchart TD

    A["Data Sources<br/>Industrial Data · Images · Documents"]

    subgraph AI["AI Intelligence"]
        direction LR
        B["Predictive AI<br/>XGBoost<br/>Optimization"]
        C["Vision AI<br/>HOG + SVM<br/>Classification"]
        D["Generative AI<br/>Gemini + RAG<br/>ChromaDB"]
    end

    subgraph INFRA["Data & Model Infrastructure"]
        direction LR
        E["Data Engineering<br/>Databricks<br/>PySpark · Delta Lake"]
        F["MLOps<br/>MLflow<br/>Unity Catalog"]
        G["Artifact Storage<br/>S3 Mock<br/>Boto3 · Moto"]
    end

    H["Industrial AI Copilot · Streamlit"]
    I["Docker Runtime"]

    A --> AI
    A --> INFRA
    AI --> H
    INFRA --> H
    H --- I

    classDef source fill:#475569,stroke:#94A3B8,color:#FFFFFF;
    classDef ai fill:#1E40AF,stroke:#60A5FA,color:#FFFFFF;
    classDef rag fill:#5B21B6,stroke:#A78BFA,color:#FFFFFF;
    classDef data fill:#9A3412,stroke:#FB923C,color:#FFFFFF;
    classDef mlops fill:#075985,stroke:#38BDF8,color:#FFFFFF;
    classDef storage fill:#166534,stroke:#4CAF80,color:#FFFFFF;
    classDef app fill:#9F1239,stroke:#FB7185,color:#FFFFFF;
    classDef docker fill:#0369A1,stroke:#38BDF8,color:#FFFFFF;

    class A source;
    class B,C ai;
    class D rag;
    class E data;
    class F mlops;
    class G storage;
    class H app;
    class I docker;
```

The local application is packaged with Docker. Local and Databricks models are trained separately; the SQL connector retrieves cloud pipeline results rather than executing the local optimization model.

## Experimental Results

### Model Performance

| Metric | Predictive Maintenance (XGBoost) | Vision AI (HOG + SVM) |
| :--- | ---: | ---: |
| Accuracy | **98.70%** | **91.82%** |
| Precision | 88.89% | 84.15% |
| Recall | 70.59% | 88.46% |
| F1-score | 78.69% | 86.25% |
| AUROC | **97.65%** | **96.01%** |
| Average Precision | 84.77% | — |

Both local models were evaluated on stratified 80/20 train/test splits (random seed 42). These are reported experimental results, not production performance guarantees. Average Precision is reported separately from AUROC.

### Process Optimization

An example run reduced the model's predicted failure risk under constraints on rotational speed, torque and mechanical power.

| Current risk | Optimized risk | Relative reduction |
| :---: | :---: | :---: |
| 98.71% | 73.79% | **25.25%** |

The grid search restricts speed, torque and power changes to ±10% and uses training-data percentile bounds for speed and torque. The reduction is a model-based demonstration, not a measured reduction in real equipment failures.

### Cloud Data Engineering

| Stage | Delta table | Records |
| :--- | :--- | ---: |
| 🟤 Bronze | `ai4i_raw` | 10,000 |
| ⚪ Silver | `ai4i_cleaned` | 10,000 |
| 🟡 Gold | `ai4i_features` | 10,000 |
| 🟢 Batch inference | `ai4i_predictions` | 10,000 |

The cloud workflow includes feature engineering, MLflow tracking, model registration in Unity Catalog and batch prediction. The Streamlit SQL integration displays pipeline counts and the top 100 high-risk records. Inference on the full Gold table is not an independent test evaluation.

### Artifact Management

- Six model and result artifacts verified in a local S3 simulation.
- Object versioning, upload/download and SHA-256 integrity verification.
- No real AWS bucket or production AWS deployment is required for the mock test.

## Repository Structure

```text
industrial-ai-copilot/
├── app.py                       # Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── train.py                  # XGBoost training and evaluation
│   ├── optimization.py           # Constrained grid search
│   ├── vision.py                 # HOG + SVM training and prediction
│   ├── create_documents.py       # Demo PDF generation
│   ├── rag.py                    # Parsing, indexing and RAG
│   ├── databricks_client.py      # Cloud SQL integration
│   └── aws_storage.py            # Local S3 mock verification
├── Dockerfile
├── requirements-runtime.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Quick Start

### 1. Install dependencies

Python 3.11 is the container runtime used for this project. On a Linux environment with the required system libraries installed:

```bash
git clone https://github.com/yuri0329/industrial-ai-copilot.git
cd industrial-ai-copilot
python -m pip install -r requirements-runtime.txt
mkdir -p data/process data/images models
```

### 2. Prepare data and train local models

- Download the [AI4I 2020 dataset](https://doi.org/10.24432/C5HS5C) and place `ai4i2020.csv` in `data/process/`.
- Download the [Magnetic Tile Defect dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.) into `data/images/`, preserving the `MT_*/Imgs/` directory structure.

```bash
python src/train.py
python src/optimization.py
python src/vision.py
python src/create_documents.py
python src/rag.py build
```

The scripts generate local model artifacts, evaluation results, demonstration documents and a persistent vector index. The embedding model requires an initial download.

### 3. Configure optional cloud services

| Environment variable | Purpose |
| :--- | :--- |
| `GEMINI_API_KEY` | Gemini answer generation |
| `DATABRICKS_SERVER_HOSTNAME` | Databricks workspace hostname |
| `DATABRICKS_HTTP_PATH` | SQL warehouse HTTP path |
| `DATABRICKS_TOKEN` | Databricks authentication token |
| `DATABRICKS_TABLE_PREFIX` | Catalog and schema, e.g. `workspace.default` |

Provide real credentials securely in the runtime environment. Never commit credentials. Without a Gemini key, the knowledge assistant supports retrieval-only mode after indexing. Databricks integration requires an accessible SQL warehouse and the four prepared Delta tables described above. The cloud training notebook is not included in this repository yet.

### 4. Run the dashboard

```bash
python -m streamlit run app.py
```

Open `http://localhost:8502` for a local installation, or use port forwarding for a remote environment.

<details>
<summary><b>Docker runtime</b></summary>

```bash
docker build -t industrial-ai-copilot:v1.1 .
```

The Dockerfile packages the CPU application runtime. Prepare and mount the generated data, models, vector database and MLflow storage separately, and pass cloud credentials at runtime when needed. The image does not contain the datasets or trained artifacts.

</details>

## Limitations & Future Work

| Current scope | Future direction |
| :--- | :--- |
| Synthetic predictive maintenance dataset | Validation on real industrial sensor data |
| Model-based optimization | Equipment-specific constraints and safety validation |
| Image-level defect classification | Defect localization and segmentation |
| Demonstration documents for RAG | Evaluation on real maintenance and quality documents |
| Local S3 mock and cloud prototype | Production deployment and automated monitoring |
| Separate AI modules | Industrial AI agent orchestration |

This repository is a research and portfolio prototype. Predicted risk scores and operating recommendations must not replace validated equipment limits, safety procedures or qualified human review. Cloud usage is subject to service availability and account limits.

---

<div align="center">

**Industrial AI Copilot**

*Applied AI · Industrial Intelligence · Data Engineering · MLOps*

</div>
