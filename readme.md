# 🩺 Multimodal AI assisted Medical Agent

Professional-grade multimodal assistant for clinical workflows. Multimodal AI assisted Medical Agent uses LangGraph to orchestrate pipelines and Google Gemini (LLM + Vision) with optional ElevenLabs for audio to provide structured clinical extraction, clinician-ready reports, and patient-facing explanations from text, images (prescriptions/notes), and audio dictation.

---

Table of contents
- Overview
- Key features
- Architecture
- Prerequisites
- Installation
- Configuration
- Running (development)
- API reference
- Security & secrets
- Troubleshooting
- Contributing
- License & contact

---

Overview
This repository implements an extensible backend and a lightweight Streamlit demo client. Inputs (text, image, audio) are normalized to text and processed by a LangGraph workflow that produces:
- Structured extraction (diagnoses, vitals, medications, advice)
- A concise doctor-facing report
- A plain-language patient explanation with Do/Don't guidance

This project is intended as a reference implementation and should not be used in production without appropriate validation, logging, access controls, and clinical governance.

Key features
- Multimodal input: text, image OCR (Gemini Vision), audio transcription (ElevenLabs / Gemini)
- Graph-based orchestration (LangGraph) for clear node separation and parallel processing
- Pydantic schemas for strong typing and predictable outputs
- Streamlit demo UI for rapid testing

Architecture
- api/         — FastAPI endpoints (text/image/audio)
- app/         — Core logic (graph, nodes, LLM wrappers, schemas, service)
- frontends/   — Streamlit demonstration application
- requirements.txt, .env.example

Prerequisites
- Python 3.8+
- Google Gemini API access (required)
- ElevenLabs API (optional: recommended for robust audio transcription)
- On Windows: Tesseract installed if you intend to fallback to pytesseract (set TESSERACT_PATH in .env)

Installation (development)
1. Clone repository
2. Create and activate venv (Windows example)
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt```
3. Copy and edit environment template
   ```powershell
   copy .env.example .env
   ```
4. Populate .env with your API keys

Configuration
- .env keys used:
  - GEMINI_API_KEY — required
  - GEMINI_MODEL_NAME — optional (defaults to gemini-1.5-pro)
  - ELEVENLABS_API_KEY — optional (recommended for audio)
  - TESSERACT_PATH — optional on Windows to point to tesseract.exe

Running (development)
- Start backend (FastAPI)
  ```powershell
  uvicorn api.main:app --reload --port 8000
  ```
- Start Streamlit demo
  ```powershell
  streamlit run frontends/streamlit_app.py
  ```
- Local endpoints
  - Backend API: http://localhost:8000
  - Streamlit UI:  http://localhost:8501
  - OpenAPI docs: http://localhost:8000/docs

API reference (selected)
- GET /health
  - Returns status
- POST /process
  - Body: { "text": "<clinical text>" }
  - Response: ProcessResponse (extraction, doctor_report, patient_explanation)
- POST /process-image
  - multipart/form-data: file (jpg/png/pdf)
- POST /process-audio
  - multipart/form-data: file (wav/mp3/m4a)

See the FastAPI docs at /docs for full schema definitions.

Security & secrets
- Do not commit .env or API keys to version control.
- Use environment-specific secret management in production (Key Vault, Parameter Store, etc.).
- Restrict backend access and add authentication before exposing externally.
- Sanitize and audit model outputs prior to clinical use.

Troubleshooting
- Fatal launcher / pip errors on Windows:
  - Run: python -m pip install -r .\requirements.txt
  - Or recreate venv:
    ```powershell
    rmdir /s /q .venv
    python -m venv .venv
    .\.venv\Scripts\activate
    python -m pip install -r .\requirements.txt
    ```
- If Gemini API errors occur ensure GEMINI_API_KEY is present and model name is correct.
- For OCR fallbacks, ensure Tesseract is installed and TESSERACT_PATH set in .env.

Contributing
- Use feature branches and PRs. Include unit tests for logic changes.
- Keep secrets out of commits. Use pre-commit hooks and linters.
- Add integration tests for graph nodes and schema validation for changes affecting outputs.

---