# Industrial AI Copilot

**End-to-End Industrial AI, Data Engineering & MLOps Platform**

A CPU-based industrial AI prototype integrating predictive maintenance, process optimization, visual inspection, document intelligence, and cloud data engineering.

## Key Features

| Module | Technology |
|---|---|
| Predictive Maintenance | XGBoost |
| Process Optimization | Constrained Grid Search |
| Vision AI | HOG + SVM |
| Document Intelligence | PyMuPDF |
| Knowledge Assistant | Gemini 3.5 Flash-Lite, RAG |
| Vector Database | FastEmbed, ChromaDB |
| Data Engineering | Databricks, PySpark, Delta Lake |
| MLOps | MLflow, Unity Catalog |
| Cloud Storage | AWS S3 Mock, Boto3, Moto |
| Application | Streamlit, Docker |

## System Architecture

```mermaid
flowchart TD
    A[Industrial Data] --> B[XGBoost]
    B --> C[Process Optimization]

    A --> D[Databricks / PySpark]
    D --> E[Bronze / Silver / Gold]
    E --> F[Cloud XGBoost]
    F --> G[MLflow / Unity Catalog]
    G --> H[Batch Inference]
    H --> I[SQL Connector]

    J[Product Images] --> K[HOG + SVM]

    L[PDF Documents] --> M[Document Parsing]
    M --> N[FastEmbed / ChromaDB]
    N --> O[Gemini RAG]

    B --> P[Local MLflow]
    K --> P

    C --> S[Streamlit]
    I --> S
    K --> S
    O --> S
    P --> S

    Q[Local Model Artifacts] --> R[S3 Mock / Boto3]
    R --> S

    S --> T[Docker]
```

## Experimental Results

| Metric | Predictive Maintenance | Vision AI |
|---|---:|---:|
| Accuracy | 98.70% | 91.82% |
| Precision | 88.89% | 84.15% |
| Recall | 70.59% | 88.46% |
| F1-score | 78.69% | 86.25% |
| AUROC | 97.65% | 96.01% |

Results were obtained from held-out test splits of the respective datasets.

### Process Optimization

- Minimization of predicted machine failure risk
- Constraint-based rotational speed and torque optimization
- Mechanical power and operating range constraints

### Data Engineering & MLOps

- Processing of 10,000 industrial data records
- Bronze, Silver, and Gold Delta tables
- Feature engineering and data validation
- MLflow experiment tracking
- Unity Catalog model registration
- Batch inference and SQL integration

### Artifact Management

- S3 API-based artifact management
- Object versioning
- Upload and download verification
- SHA-256 integrity checks
- Six artifacts successfully verified using Moto

## Getting Started

```bash
pip install -r requirements-runtime.txt
```

Prepare the datasets, trained models, document collection, and vector database.

Configure Gemini and Databricks credentials through environment variables.

```bash
python -m streamlit run app.py
```

### Docker

```bash
docker build -t industrial-ai-copilot:v1.1 .
```

The Docker image provides the application runtime. Model artifacts and data must be prepared and mounted separately.

## Datasets

- [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C)
- [Magnetic Tile Defect Dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.)

## Limitations

- Predictive maintenance uses synthetic industrial data.
- Process optimization is based on predicted risk rather than validated physical equipment outcomes.
- Vision AI performs image-level classification, not defect localization.
- RAG uses demonstration documents.
- AWS S3 functionality is validated through local simulation using Moto.
- Cloud integrations are subject to free-tier availability and usage limits.

## Future Work

- Real-world industrial data integration
- Defect localization and segmentation
- Automated model monitoring and retraining
- Production cloud deployment
- Industrial AI agent orchestration
