# Brain Cell Atlas: Language Genes

An interactive platform for exploring single-cell RNA-seq data from the human middle temporal gyrus (MTG), with a focus on genes linked to language disorders.

**[Live demo](https://brain-cell-atlas.streamlit.app/)** · **[API documentation](https://brain-cell-genes-atlas.vercel.app/docs)**

## Overview

| | |
|---|---|
| Cells | 9,958 |
| Genes analyzed | 3,000 |
| Cell types | 8 |

## Dashboard

| Page | Purpose |
|---|---|
| **The Atlas** | Dataset summary and cell type distribution |
| **Gene Inspector** | Gene expression across cell types (for example `SLC17A7`, `GAD1`) |
| **Model Performance** | Evaluation of the cell type classifier |
| **Language Genes** | Exploration of language-related genes |
| **Data Quality** | Quality information for the dataset |

## Architecture

```
Browser  →  Streamlit dashboard  →  FastAPI backend  →  dataset and classifier
            (Streamlit Cloud)       (Vercel)            (Google Drive)
```

- **Backend (`deploy/api`)**: loads the `.h5ad` dataset and classifier, and serves them over a REST API.
- **Frontend (`deploy/dashboard`)**: requests data from the API and draws the visualizations.
- **Data**: the dataset (about 56 MB) and classifier (about 17 MB) are downloaded automatically when the API starts.

## Run locally

Requires Python 3.11 or higher on Linux, macOS or WSL.

```bash
git clone https://github.com/traybug23/brain-cell-atlas
cd brain-cell-atlas
python3 -m venv venv
source venv/bin/activate
pip install -r deploy/api/requirements.txt -r deploy/dashboard/requirements.txt
```

Start the backend:

```bash
cd deploy/api
uvicorn app:app --port 8000 --reload
```

The dashboard uses the deployed API by default. To use your local backend, set `API_URL` in `deploy/dashboard/app.py` to `http://localhost:8000`.

In a second terminal, from the project root:

```bash
source venv/bin/activate
streamlit run deploy/dashboard/app.py
```

Open `http://localhost:8501`. Restore the deployed `API_URL` before pushing.

## Deployment

**Backend (Vercel)**

- Root directory: `deploy/api`
- Framework preset: FastAPI
- Environment variables: `DATA_FILE_ID`, and `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (the bundle exceeds the standard size limit)

**Frontend (Streamlit Community Cloud)**

- Branch: `master`
- Main file: `deploy/dashboard/app.py`

## Project structure

```
.
├── deploy/
│   ├── api/          # FastAPI backend
│   └── dashboard/    # Streamlit frontend
└── notebooks/        # Analysis and model training
```