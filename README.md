# Ontology-Enhanced RAG Counselling Chatbot for Undergraduate Students

An offline-capable undergraduate student support and preliminary guidance chatbot combining:
- **Local LLM via Ollama** for grounded response generation, ambiguity clarification, abstention, and referral guidance.
- **RAG Pipeline (FAISS + SQLite + SentenceTransformers)** for retrieving evidence from curated student-support documents.
- **Ontology (`Owlready2` / `.owl`)** for structured representation of student concerns, guidance documents, support resources, and referral pathways.

> **Disclaimer:** This system provides preliminary informational support and signposting to university/local resources only. It does **not** provide medical or psychological diagnosis, clinical therapy, or replace qualified counsellors or emergency services.

## Project Structure

```text
counselling_rag_bot/
├── data/
│   └── kb_docs/
│       ├── 01_academic_study_planning.md
│       ├── 02_exam_stress_time_management.md
│       ├── 03_adjustment_student_wellbeing.md
│       └── 04_counselling_advising_support.md
├── ontology/
│   └── student_support.owl
├── vector_store/
│   ├── faiss_index/
│   └── kb_metadata.sqlite
├── src/
│   ├── build_ontology.py
│   ├── ingest_kb.py
│   ├── ontology_engine.py
│   ├── rag_pipeline.py
│   └── app.py
├── requirements.txt
└── README.md
```

## Setup Instructions

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install and start Ollama, then pull a local model:**
   ```bash
   ollama serve
   ollama pull llama3.2
   ```

4. **Build the ontology:**
   ```bash
   python src/build_ontology.py
   ```