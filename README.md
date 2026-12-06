# NyayaRakshak: AI-Driven Legal Intelligence for Citizens

**NyayaRakshak** is a conversational legal information retrieval system designed to simplify access to Indian criminal law for ordinary citizens. Built on a Retrieval-Augmented Generation (RAG) architecture, it answers natural-language legal queries grounded in the **Bharatiya Nyaya Sanhita (BNS), 2023** and **Indian Supreme Court Judgments (2016 onwards)**, providing verifiable source citations alongside generated explanations.

> **Disclaimer:** NyayaRakshak is intended strictly for educational and informational access to public legal resources. It does not constitute formal legal advice or replace professional legal counsel.

---

## Key Features

* **Natural-Language Legal Q&A:** Describe a legal scenario or ask statutory questions in plain language without needing prior knowledge of exact section numbers or legal jargon.
* **Grounded RAG Pipeline:** Uses PyPDF, LlamaIndex, and ChromaDB semantic search to retrieve relevant overlapping legal text chunks before generating responses via OpenRouter-served LLMs.
* **Verifiable Legal Citations:** Returns document names, page numbers, legal classifications, and supporting text snippets so users can inspect and verify every answer.
* **Full-Stack Web Application:** Built with FastAPI and React, supporting user authentication, multi-session chat management, stored conversation history, and source citation inspection.

---

## System Architecture

NyayaRakshak follows a five-layer architecture:
1. **User Input Layer (React + Vite):** Conversational web interface for submitting queries, managing chat sessions, and inspecting legal citations.
2. **Application & API Layer (FastAPI):** Handles user authentication, session persistence, and communication between the frontend, database, and AI pipeline.
3. **Legal Knowledge Base Layer (ChromaDB + PyPDF):** Stores vector embeddings and metadata for the *Handbook on the Bharatiya Nyaya Sanhita, 2023* (Ministry of Home Affairs) and the *Indian Supreme Court Judgments (2016)* dataset.
4. **Retrieval-Augmented Generation Layer (LlamaIndex + OpenRouter):** Performs semantic vector retrieval over ChromaDB and supplies grounded context to OpenAI-compatible LLMs via OpenRouter.
5. **Response & Session Management Layer:** Delivers structured answers paired with source citations and persists conversation logs.

---

## Evaluation Results (100-Query BNS Benchmark)

Evaluated across **100 benchmark queries** spanning **nine legal categories** of the Bharatiya Nyaya Sanhita (BNS), 2023:

### Overall Performance

| Metric | Score |
| :--- | :---: |
| **Answer Correctness** | **97.0%** (97/100) |
| **Citation Support** | **97.0%** (97/100) |
| **Groundedness** | **97.0%** (97/100) |
| **Retrieval Hit Rate** | **96.0%** (96/100) |
| **Mean Retrieval Precision** | **14.29%** (~6.7 sections retrieved/query) |
| **Average Response Latency** | **16.37s** (Median: 15.33s \| P95: 29.31s) |

### Category-Wise Breakdown

| BNS Legal Category | Queries | Retrieval Hit | Answer Correct | Citation Support | Groundedness | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offences against women and children | 21 | 100% | 100% | 100% | 95.2% | 16.54 s |
| Offences against the human body | 17 | 100% | 100% | 100% | 100% | 13.86 s |
| Property offences | 15 | 100% | 100% | 100% | 100% | 15.27 s |
| Preliminary and definitions | 11 | 72.7% | 72.7% | 72.7% | 81.8% | 14.40 s |
| Public justice and administration | 10 | 90.0% | 100% | 100% | 100% | 18.13 s |
| General exceptions | 9 | 100% | 100% | 100% | 100% | 14.37 s |
| Public order and public tranquillity | 6 | 100% | 100% | 100% | 100% | 22.18 s |
| State, public servants and public safety | 6 | 100% | 100% | 100% | 100% | 22.88 s |
| Documents, intimidation and reputation | 5 | 100% | 100% | 100% | 100% | 17.14 s |

---

## Repository Structure

```text
NyayaRakshak/
├── backend/
│   ├── Data/               # Extracted BNS statutory JSON data
│   ├── database.py         # User & chat session database logic
│   ├── indexer.py          # Document chunking & ChromaDB embedding pipeline
│   ├── main.py             # FastAPI server and API endpoints
│   ├── rag_engine.py       # LlamaIndex retrieval & OpenRouter LLM generation
│   └── requirements.txt    # Python dependencies
├── evaluation/
│   ├── evaluate_rag_100.py # 100-query BNS benchmark evaluation script
│   └── evaluation_100_final_judged.csv
├── frontend/
│   ├── src/                # React application components
│   ├── package.json        # Node dependencies
│   └── vite.config.js      # Vite configuration
└── README.md
```

---

## Dataset Setup

Raw PDF documents and local vector indices are excluded via `.gitignore` to keep the repository lightweight. To rebuild the ChromaDB vector store locally:

1. **Bharatiya Nyaya Sanhita (BNS), 2023:** Obtain the *Handbook on the Bharatiya Nyaya Sanhita, 2023* published by the Ministry of Home Affairs, Government of India.
2. **Supreme Court Judgments:** Download the `Indian-law-supreme-court-judgements-2016` dataset from [Hugging Face](https://huggingface.co "Hugging Face").
3. Run `backend/indexer.py` to process, chunk, and index the corpus into ChromaDB.

---

## Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com
cd NyayaRakshak
```

### 2. Backend Setup (FastAPI & RAG)
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file inside `backend/` with your API credentials:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Build the vector index and start the FastAPI server:
```bash
python indexer.py
uvicorn main:app --reload --port 8000
```

### 3. Frontend Setup (React + Vite)
```bash
cd ../frontend
npm install
npm run dev
```

### 4. Running the Benchmark Evaluation (Optional)
```bash
cd ../evaluation
python evaluate_rag_100.py
```

---

## Authors

* **K. S. Shashikala** — Department of AI & ML, New Horizon College of Engineering, Bangalore, India
* **A. Navin** — Department of AI & ML, New Horizon College of Engineering, Bangalore, India
* **Ayush Roy** — Department of AI & ML, New Horizon College of Engineering, Bangalore, India
* **K. L. Sudheer Reddy** — Department of AI & ML, New Horizon College of Engineering, Bangalore, India
* **C. Yashwanth** — Department of AI & ML, New Horizon College of Engineering, Bangalore, India
