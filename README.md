# 🤖 ADSLM — Adaptive Data Science Language Model

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-189F50?style=for-the-badge)
![Cloudflare](https://img.shields.io/badge/Cloudflare_Tunnel-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)

> **ADSLM (Adaptive Data Science Language Model)** is an industrial-grade **AutoML + AI Data Science Copilot** system. It autonomously profiles tabular datasets, detects ML tasks (Classification, Regression, Clustering, Time-Series), executes data-leakage-free preprocessing, trains and benchmarks multiple algorithms, generates explainable AI (XAI) feature importances, performs regulatory compliance audits (EU AI Act, GDPR, ISO 27001), and generates tailored natural-language insights adapted to Beginner, Intermediate, and Expert audiences.

*(Note: ADSLM is an adaptive AutoML and structured natural-language insight generation engine designed for industrial data science workflows, rather than a generative text LLM like GPT/Llama).*

---

## 💡 What Does ADSLM Do? *(Simple Overview)*

Think of ADSLM as a **smart assistant for your data**. You give it a spreadsheet (CSV file), and it does all the hard work automatically:

```mermaid
flowchart LR
    A["📂 You Upload\na Spreadsheet\n(CSV file)"] --> B["🔍 ADSLM\nReads & Checks\nYour Data"]
    B --> C{"🤔 What type\nof question\nare you asking?"}
    C -->|"Will something\nbreak / fail?"| D["🏷️ Classification\n(Yes/No answers)"]
    C -->|"How much /\nhow many?"| E["📈 Regression\n(Number prediction)"]
    C -->|"Find hidden\ngroups"| F["🔵 Clustering\n(Group detection)"]
    C -->|"Predict future\nvalues"| G["⏱️ Time-Series\n(Trend forecasting)"]
    D & E & F & G --> H["🤖 Trains &\nCompares\nMultiple AI Models"]
    H --> I["🏆 Picks the\nBest Model\nAutomatically"]
    I --> J["📝 Explains Results\nin Plain English\n(for your skill level)"]
    J --> K["📄 Generates\nPDF / TXT\nReport"]
```

> **In short:** Upload your data → Get a full AI analysis, the best model, plain-language insights, and a downloadable report — no coding needed.

---

## 🌐 Hybrid Deployment Architecture

The production demo follows a hybrid cloud-and-edge architecture:

```mermaid
flowchart TD
    User["👤 Anyone on the Internet\n(opens the web app)"]
    SC["☁️ Streamlit Cloud\nThe visual website\nfrontend/app.py"]
    CF["🛡️ Cloudflare Tunnel\nSecure HTTPS bridge\nhttps://xxxx.trycloudflare.com"]
    Laptop["💻 Developer's Laptop\nRunning locally"]
    FA["⚙️ FastAPI Backend\nmain.py — port 8000"]
    ML["🤖 ADSLM ML Pipeline\nAutoML · XAI · Audit · Reports"]

    User -->|"Opens website"| SC
    SC -->|"Sends data via HTTPS"| CF
    CF -->|"Forwards securely"| Laptop
    Laptop --> FA
    FA --> ML
    ML -->|"Results + Report"| FA
    FA -->|"JSON Response"| CF
    CF -->|"Back to website"| SC
    SC -->|"Shows results to"| User
```

- **Frontend**: Deployed publicly on **Streamlit Community Cloud** (or executed locally).
- **Backend**: **FastAPI** server running on the developer laptop (`0.0.0.0:8000`).
- **Secure Bridge**: **Cloudflare Tunnel** exposes the local FastAPI backend securely over public HTTPS.
- **Dynamic Configuration**: Streamlit dynamically discovers the backend via `st.secrets["API_URL"]`.
- **In-Memory Report Delivery**: Generated PDF (`report_pdf_base64`) and TXT (`report_text`) reports are returned directly in the `/orchestrate` JSON response with zero disk footprint, while `GET /report/{filename}` serves any files stored in `reports/`.

---

## 📋 Table of Contents

- [What Does ADSLM Do?](#-what-does-adslm-do-simple-overview)
- [Overview & Features](#-overview--features)
- [Hybrid Deployment Architecture](#-hybrid-deployment-architecture)
- [Local Quick Start (3 Terminals)](#-local-quick-start-3-terminals)
- [Cloudflare Tunnel Setup](#-cloudflare-tunnel-setup)
- [Streamlit Cloud Deployment](#-streamlit-cloud-deployment)
- [API Reference](#-api-reference)
- [Pipeline Workflow](#-pipeline-workflow)
- [Supported ML Models](#-supported-ml-models)
- [User Expertise Levels](#-user-expertise-levels)
- [Regulatory & AI Governance](#-regulatory--ai-governance)
- [Troubleshooting](#-troubleshooting)
- [Limitations & Architecture Notes](#-limitations--architecture-notes)

---

## 🌟 Overview & Features

1. **Automated Dataset Health Profiling**: Identifies missing cells, data types, duplicate records, outliers, and candidate prediction targets.
2. **Intelligent Task Detection**: Automatically maps data to `Classification`, `Regression`, `Clustering`, or `Time-Series`.
3. **Data Leakage Prevention**: Separates train and test folds *prior* to fitting imputation and scaling transformers.
4. **Context-Aware Model Recommendation & Benchmarking**: Ranks and trains multiple model families (Random Forest, XGBoost, SVM, Linear/Logistic, KMeans).
5. **Explainable AI (XAI)**: Computes feature importance rankings and model decision profiles.
6. **Adaptive Natural-Language Insights**: Generates plain English explanations adapted to 3 expertise tiers.
7. **Big Data & Telemetry Profiler**: Estimates PySpark RAM, worker executor distribution, and Delta Lake/Parquet partitioning.
8. **Automated AI Governance**: EU AI Act risk tiering, GDPR PII scanning, and ISO 27001 audit logging.
9. **Multi-Format Report Generation**: Creates timestamped PDF (`report_pdf_base64`) and TXT (`report_text`) audit reports in-memory with zero disk footprint.

---

## 🚀 Local Quick Start (3 Terminals)

### 1. Prerequisites & Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Local Secrets Configuration
Create `.streamlit/secrets.toml` in the project root (pre-configured):
```toml
API_URL = "http://127.0.0.1:8000"
```

### 3. Launch the 3 Services

#### Terminal 1 — Start FastAPI Backend
```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```
- Interactive API Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

#### Terminal 2 — Start Secure Tunnel (Choose Cloudflare or Ngrok)

**Option A: Cloudflare Tunnel (Quick & Free)**
```powershell
# Standard command (if in PATH):
cloudflared tunnel --url http://localhost:8000

# Full Windows executable command:
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:8000
```
> Copy the generated HTTPS URL (e.g., `https://xxxx.trycloudflare.com`).

**Option B: Ngrok (Permanent Static Domain — URL Never Changes)**
```powershell
# Standard command:
ngrok http --domain=vegetative-companionably-juli.ngrok-free.dev 8000

# Full Windows executable command:
& "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ngrok.Ngrok_Microsoft.Winget.Source_8wekyb3d8bbwe\ngrok.exe" http --domain=vegetative-companionably-juli.ngrok-free.dev 8000
```

#### Terminal 3 — Start Streamlit Frontend (Local Testing)
```powershell
streamlit run frontend/app.py
```
- Local Streamlit UI: `http://localhost:8501`

---

## 🛡️ Cloudflare Tunnel Setup Details

To connect a public Streamlit Cloud app to your local FastAPI backend using Cloudflare:

### 1. Install Cloudflared on Windows
```powershell
winget install Cloudflare.cloudflared
```
*(Or download `cloudflared-windows-amd64.msi` directly from [Cloudflare GitHub Releases](https://github.com/cloudflare/cloudflared/releases)).*

### 2. Complete Launch Command
```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:8000
```

### 3. Copy the Public HTTPS URL
`cloudflared` outputs a public HTTPS address:
```text
https://random-assigned-subdomain.trycloudflare.com
```

---

## ☁️ Streamlit Cloud Deployment

1. **Push your repository** to GitHub (excluding `.streamlit/secrets.toml`, reports, and cache):
   ```bash
   git add .
   git commit -m "Deploy ADSLM to Streamlit Cloud"
   git push origin main
   ```
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and click **"New app"**.
3. Select your repository, branch (`main`), and set the main file path:
   ```text
   frontend/app.py
   ```
4. Click **"Advanced settings"** -> **"Secrets"**, and paste your tunnel URL:
   ```toml
   # If using Cloudflare Tunnel:
   API_URL = "https://random-assigned-subdomain.trycloudflare.com"

   # Or if using your permanent Ngrok domain:
   API_URL = "https://vegetative-companionably-juli.ngrok-free.dev"
   ```
5. Click **"Deploy"**. Your Streamlit Cloud app will communicate securely with your local FastAPI pipeline.


---

## 🔌 API Reference

### Core Endpoints

All pipeline and report endpoints are mounted at both root (`/`) and `/api/v1` (e.g. `/api/v1/orchestrate`).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Backend status probe for health monitoring |
| `GET` | `/` | Welcome endpoint and API directory |
| `POST` | `/analyze` | Dataset profiling and health check without training |
| `POST` | `/orchestrate` | Full end-to-end ML pipeline (analysis, training, XAI, governance, report) |
| `GET` | `/report/{filename}` | Secure download for generated PDF, TXT, or JSON reports |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/redoc` | ReDoc API documentation |

### Example Pipeline Request (`/orchestrate`)
```bash
curl -X POST http://localhost:8000/orchestrate \
  -F "file=@datasets/predictive_maintenance.csv" \
  -F "target_column=Fault" \
  -F "expertise_level=intermediate"
```

### Example Report Download (`/report/{filename}`)
```bash
curl -O http://localhost:8000/report/adslm_report_20260906_131206.pdf
```

---

## 🔄 Pipeline Workflow

> Here is exactly what happens inside ADSLM from the moment you click "Analyze" to when you receive your report:

```mermaid
flowchart TD
    A["📂 Step 1 — Upload CSV\nUser uploads spreadsheet via Streamlit"]
    B["🔬 Step 2 — Data Health Check\nCounts rows/columns, spots missing values,\nfinds outliers & duplicates"]
    C["🧭 Step 3 — Task Detection\nFigures out what kind of AI problem this is:\nClassification / Regression / Clustering / Time-Series"]
    D["🔧 Step 4 — Smart Preprocessing\nCleans data, fills gaps, converts text to numbers —\ntrain and test kept SEPARATE to prevent cheating"]
    E["📋 Step 5 — Model Shortlist\nPicks the best-suited algorithms for your data size & task"]
    F["🏋️ Step 6 — Train & Compare\nTrains ALL shortlisted models side-by-side\nand measures their accuracy"]
    G["🏆 Step 7 — Pick the Winner\nSelects the highest-scoring model automatically"]
    H["🔍 Step 8 — Explain the Model\nShows WHICH data columns mattered most\nand WHY the model made its decisions"]
    I["📡 Step 9 — Big Data & Compliance\nEstimates cloud resource needs · Scans for\nprivate data (GDPR) · AI risk audit (EU AI Act)"]
    J["💬 Step 10 — Write Insights\nGenerates plain-English explanation of everything\ntailored to: Beginner / Intermediate / Expert"]
    K["📄 Step 11 — Create Report\nGenerates a downloadable PDF + TXT report\n(returned instantly, nothing stored on server)"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

---

## 📊 Supported ML Models

> ADSLM picks the right tool for the right job. Here is a visual map of which AI algorithms are used for each type of problem:

```mermaid
flowchart LR
    Root["🤖 ADSLM\nAuto-selects\nbased on your data"]

    Root --> C["🏷️ Classification\nIs something True or False?"]
    Root --> R["📈 Regression\nPredict a number"]
    Root --> K["🔵 Clustering\nFind hidden groups"]
    Root --> T["⏱️ Time-Series\nPredict future trends"]

    C --> C1["Logistic Regression\n(fast & interpretable)"]
    C --> C2["Random Forest\n(powerful ensemble)"]
    C --> C3["XGBoost\n(competition winner)"]
    C --> C4["SVM\n(handles complex shapes)"]

    R --> R1["Linear Regression\n(simple & fast)"]
    R --> R2["Random Forest Regressor\n(robust to noise)"]
    R --> R3["XGBoost Regressor\n(high accuracy)"]

    K --> K1["KMeans\n(fixed number of groups)"]
    K --> K2["DBSCAN\n(finds irregular shapes)"]

    T --> T1["ARIMA proxy\n(via LinearRegression)"]
    T --> T2["Prophet proxy\n(via RandomForest)"]
```

| Task Type | Implemented Algorithms |
|-----------|------------------------|
| **Classification** | Logistic Regression, Random Forest Classifier, XGBoost Classifier, Support Vector Classifier (SVC) |
| **Regression** | Linear Regression, Random Forest Regressor, XGBoost Regressor |
| **Clustering** | KMeans, DBSCAN |
| **Time-Series** | Tabular temporal models (`ARIMA` via LinearRegression, `Prophet` via RandomForestRegressor on temporal features) |

---

## 🎓 User Expertise Levels

ADSLM tailors its language to whoever is reading — the same results, explained three different ways:

```mermaid
flowchart LR
    Result["🏆 AI Analysis\nComplete"]

    Result --> B["🟢 Beginner\nMode"]
    Result --> I["🟡 Intermediate\nMode"]
    Result --> E["🔴 Expert\nMode"]

    B --> B1["Plain English 🗣️\nNo jargon · Uses everyday\nanalogies & emojis\nIdeal for: Managers,\nstakeholders, students"]
    I --> I1["Balanced 📊\nTechnical terms explained\nwith context & numbers\nIdeal for: Analysts,\njunior data scientists"]
    E --> E1["Full Technical 🔬\nStatistical details,\nalgorithm internals,\nengineering caveats\nIdeal for: Data scientists,\nML engineers"]
```

- **Beginner**: Strips ML jargon, uses intuitive everyday analogies, and highlights emoji indicators for floor operators.
- **Intermediate**: Natural language insights with balanced technical clarity (default).
- **Expert**: Rigorous statistical summaries, algorithmic details, and engineering caveats for data scientists.

---

## 🏭 Regulatory & AI Governance

ADSLM automatically runs three compliance checks on every analysis to keep your AI usage legal and auditable:

```mermaid
flowchart LR
    Audit["🏛️ Compliance\nAudit Engine"]

    Audit --> EU["🇪🇺 EU AI Act\n2024/2026"]
    Audit --> GDPR["🔐 GDPR\nPrivacy Audit"]
    Audit --> ISO["📋 ISO 27001\nTraceability Score"]

    EU --> EU1["Categorises risk level:\n🟥 High Risk — safety-critical\n🟨 Medium Risk — decision support\n🟩 Low Risk — analytics only\nLists your legal obligations"]

    GDPR --> GDPR1["Scans all columns for\nprivate/sensitive data:\n📧 Email addresses\n📱 Phone numbers\n🌐 IP addresses\nFlags PII automatically"]

    ISO --> ISO1["Generates audit score\n0 to 100 based on:\n✔ Data isolation\n✔ Logging & traceability\n✔ XAI explainability"]
```

- **EU AI Act (2024/2026)**: Categorizes the workload risk tier (e.g. High Risk for safety-critical assets) and lists compliance obligations.
- **GDPR Privacy Audit**: Scans columns and content for Personally Identifiable Information (PII) like emails, IPs, and phone numbers.
- **ISO 27001 Traceability**: Generates an audit compliance score (0–100) reflecting data isolation, logging, and XAI explainability.

---

## 🔧 Troubleshooting

### 1. `[Errno 10048] address already in use: 8000`
If port 8000 is occupied by a previous uvicorn session:
```powershell
# Kill all python processes holding port 8000
Get-Process python | Stop-Process -Force
```

### 2. `cloudflared : The term is not recognized`
Run with the absolute path or add to your session PATH:
```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:8000
```

### 3. Streamlit Backend Connection Error
Ensure:
1. `uvicorn` is running in Terminal 1.
2. If on Streamlit Cloud, verify `API_URL` in **Streamlit Settings -> Secrets** matches your active Cloudflare Tunnel URL.

---

## ⚠️ Limitations & Architecture Notes

1. **Local Backend Execution**: For this demo architecture, the FastAPI backend and model training engine run on your local laptop. Your laptop and Cloudflare Tunnel must remain active while accessing the Streamlit Cloud frontend.
2. **Session Persistence**: Cloudflare quick tunnels generate a dynamic URL on restart; update Streamlit Cloud Secrets with the new tunnel URL if the tunnel is restarted.
3. **Report Storage**: `/orchestrate` generates reports in-memory (`report_text` and `report_pdf_base64` in the JSON response) to keep the backend stateless with zero disk footprint; `GET /report/{filename}` serves any files explicitly saved to `reports/`.

---

## 📜 Verification & Testing

Run the deployment verification suite locally:
```bash
python test_deployment.py
```
This tests:
- `/health` and `/` endpoints
- Local `.streamlit/secrets.toml` configuration
- `/orchestrate` full pipeline execution
- In-memory PDF/TXT report generation with zero disk footprint in `reports/`
- `/report/{filename}` path traversal prevention
- Empty and non-CSV file upload rejection

You can also run the service-layer pipeline smoke test:
```bash
python test_pipeline.py
```
