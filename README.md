# Nyaya Rakshak: AI-Driven Legal Intelligence for Citizens

**Nyaya Rakshak** is a conversational legal information retrieval system designed to make Indian criminal law accessible, understandable, and verifiable for ordinary citizens. Built on a Retrieval-Augmented Generation (RAG) architecture, it answers natural-language legal queries grounded in the **Bharatiya Nyaya Sanhita (BNS), 2023** and **Indian Supreme Court Judgments (2016–2022)**, providing traceable source citations alongside every response.

> **Disclaimer:** Nyaya Rakshak is intended strictly for educational and informational access to public legal texts. It does not constitute formal legal advice.

---

## Key Features

* **Natural-Language Legal Q&A:** Ask scenario-based or statutory questions in plain English without needing to know exact section numbers or legal jargon.
* **Grounded RAG Pipeline:** Retrieves relevant overlapping text chunks from an indexed corpus of 8,649 legal document chunks before generating responses, minimizing LLM hallucinations.
* **Traceable Legal Citations:** Displays document names, page numbers, legal classifications, and supporting text snippets whenever relevant sources are retrieved.
* **Full-Stack Web Application:** Features user authentication, multi-session chat history, and an interactive source-citation inspector.

---

## System Architecture

Nyaya Rakshak follows a five-layer architecture:
1. **User Input Layer (React):** Conversational UI for submitting queries, managing sessions, and inspecting citations.
2. **Application & API Layer (FastAPI):** Handles user authentication, chat persistence, and request orchestration.
3. **Legal Knowledge Base Layer (ChromaDB + PyPDF):** Stores vector embeddings and metadata for the BNS 2023 Handbook and 481 Supreme Court judgment PDFs.
4. **RAG Layer (LlamaIndex + OpenRouter):** Performs semantic vector retrieval and passes grounded context to an LLM served via OpenRouter.
5. **Response & Session Management Layer:** Formats answers with filtered source citations and saves chat history.

---

## Evaluation Results

Evaluated across **500 test cases** (100 queries each across BNS statutory provisions, legal definitions, punishments/penalties, Supreme Court case law, and real-world scenarios):

| Metric | Score |
| :--- | :---: |
| **Overall Answer Accuracy** | **94.20%** |
| **Retrieval Precision** | **93.12%** |
| **Retrieval Recall** | **92.37%** |
| **Retrieval F1 Score** | **92.74%** |
| **Citation Relevance** | **91.86%** |
| **Groundedness** | **91.23%** |
| **Median Response Time** | **3.8s** (Avg: 4.2s) |

---

## Tech Stack

* **Frontend:** React, JavaScript, HTML/CSS
* **Backend:** Python, FastAPI
* **RAG & Orchestration:** LlamaIndex, PyPDF
* **Vector Database:** ChromaDB
* **LLM Provider:** OpenRouter API

---

## Dataset Setup

Because the vector index and raw PDFs exceed GitHub's file size limits, they are excluded from this repository. To rebuild the knowledge base locally:

1. **Bharatiya Nyaya Sanhita (BNS), 2023:** Download the *Handbook on the Bharatiya Nyaya Sanhita, 2023* published by the Ministry of Home Affairs, Government of India.
2. **Supreme Court Judgments:** Download the `Indian-law-supreme-court-judgements-2016` dataset (481 PDFs) from [Hugging Face](https://huggingface.co "Hugging Face").
3. Place the PDFs inside `data/pdfs/` and run the ingestion script to generate the ChromaDB vector store.

---

## Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com<your-username>/nyaya-rakshak.git
cd nyaya-rakshak
```

### 2. Backend Setup (FastAPI & RAG)
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the `backend/` directory (refer to `.env.example`):
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
CHROMA_DB_PATH=./chroma_db
```

Ingest the legal corpus and start the API server:
```bash
python ingest.py
uvicorn main:app --reload --port 8000
```

### 3. Frontend Setup (React)
```bash
cd ../frontend
npm install
npm start  # Or: npm run dev
```

---