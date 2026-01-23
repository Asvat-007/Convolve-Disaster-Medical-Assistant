# 🩺 Convolve — Disaster + Medical Safety Assistant

Convolve is an AI-powered assistant that provides **instant safety guidance** during:
- 🏥 Medical emergencies (burns, bleeding, chest pain, fever)
- 🌪️ Disaster situations (earthquake, flood, fire, heatwave)

It uses **RAG (Retrieval Augmented Generation)**:
✅ Qdrant Vector DB for semantic retrieval  
✅ SentenceTransformers embeddings for searching knowledge  
✅ Groq LLM for grounded answer generation  
✅ FastAPI backend + Streamlit frontend (dark mode)

---

## ✅ Key Features

### 📌 Knowledge Ingestion (PDF + JSON)
- Upload PDF/JSON files or ingest by file path
- Text is chunked and embedded
- Stored as vector points in Qdrant Cloud

### 🔍 Retrieval + Answering (RAG)
- User query → embedding → Top-K chunks retrieved from Qdrant
- Groq generates an answer using retrieved context
- Response contains:
  - `answer`
  - `sources` (score + preview)
  - `safety_steps`
  - `emergency_contacts_suggestion`
  - `llm_used`

### ♻️ Duplicate Handling (Memory Update)
- Prevents duplication by using:
  - `delete_by_source(source)` before re-ingestion
- Ensures uploaded files replace older data instead of duplicating.

### 🖤 Frontend (Streamlit Dark UI)
- Upload + Ask + Output in one UI
- Shows answer, safety steps, emergency contacts, and sources

---

## 🧠 Tech Stack
- **Backend:** FastAPI (Python)
- **Frontend:** Streamlit
- **Vector Database:** Qdrant Cloud
- **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`, 384 dim)
- **LLM:** Groq
- **PDF Extraction:** PyMuPDF (fitz)

---

## 📁 Project Structure

Convolve/
│── app/
│ ├── main.py
│ ├── config.py
│ ├── embeddings.py
│ ├── qdrant_db.py
│ ├── schemas.py
│ ├── groq_llm.py
│
│── pipelines/
│ ├── chunking.py
│ ├── ingest_json.py
│ ├── ingest_pdf.py
│
│── data/
│ ├── medical_kb.json
│
│── .streamlit/
│ ├── config.toml
│
│── frontend_app.py
│── requirements.txt
│── README.md
│── .env


---

## ✅ Setup & Run (Windows PowerShell)

### 1️⃣ Open project folder
```powershell
Use your Own File Directory
cd D:\Convolve
D:\Convolve\.venv\Scripts\python.exe -m pip install -r requirements.txt

In a new powershell tab use this 

cd D:\Convolve
D:\Convolve\.venv\Scripts\python.exe -m uvicorn app.main:app --reload

Frontend UI:
cd D:\Convolve
D:\Convolve\.venv\Scripts\python.exe -m streamlit run frontend_app.py

http://localhost:8501
