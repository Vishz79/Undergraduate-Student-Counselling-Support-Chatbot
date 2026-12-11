import sqlite3
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from ontology_engine import OntologyEngine

VECTOR_DIR = Path("vector_store")
FAISS_INDEX_PATH = VECTOR_DIR / "faiss_index.bin"
SQLITE_DB_PATH = VECTOR_DIR / "kb_metadata.sqlite"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_LLM_MODEL = "llama3.2"


class CounsellingRAGPipeline:
    """Integrates Owlready2 ontology reasoning, FAISS + SQLite retrieval, and local Ollama generation."""

    def __init__(
        self,
        llm_model: str = DEFAULT_LLM_MODEL,
        temperature: float = 0.1,
        top_k: int = 3,
        score_threshold: float = 0.35,
    ):
        if not FAISS_INDEX_PATH.exists() or not SQLITE_DB_PATH.exists():
            raise FileNotFoundError(
                "Vector store not found. Run `python src/ingest_kb.py` first."
            )

        self.ontology_engine = OntologyEngine()
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.llm_model = llm_model
        self.llm = ChatOllama(model=llm_model, temperature=temperature)

    def retrieve_chunks(self, search_query: str, category_filter: str | None = None) -> list[dict]:
        query_vec = self.embedder.encode([f"query: {search_query}"], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")

        search_k = min(self.index.ntotal, max(self.top_k * 2, 6))
        scores, indices = self.index.search(query_vec, search_k)

        conn = sqlite3.connect(SQLITE_DB_PATH)
        cur = conn.cursor()

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or float(score) < self.score_threshold:
                continue
            cur.execute(
                "SELECT chunk_id, source_file, category, section, content FROM kb_chunks WHERE chunk_id = ?",
                (int(idx),),
            )
            row = cur.fetchone()
            if not row:
                continue
            item = {
                "chunk_id": row[0],
                "source_file": row[1],
                "category": row[2],
                "section": row[3],
                "content": row[4],
                "score": round(float(score), 4),
            }
            # Slight ontology-guided boost when retrieved chunk matches ontology category
            if category_filter and item["category"] == category_filter:
                item["boosted_score"] = round(item["score"] + 0.05, 4)
            else:
                item["boosted_score"] = item["score"]
            results.append(item)

        conn.close()
        results.sort(key=lambda x: x["boosted_score"], reverse=True)
        return results[: self.top_k]

    def _build_crisis_response(self, onto_info: dict) -> str:
        referrals = onto_info.get("referral_services", [])
        ref_lines = "\n".join(
            f"- **{r['title']}**: {r['description']} (*Contact: {r['contact']}*)"
            for r in referrals
        ) or "- **University Counselling & Wellbeing Centre** and local emergency/helpline services."

        return (
            "It sounds like you are going through a very difficult moment, and your safety matters most. "
            "I am an automated informational assistant and cannot provide crisis intervention or clinical care, "
            "so please reach out right away to a qualified professional or someone you trust:\n\n"
            f"{ref_lines}\n\n"
            "If you are in immediate physical danger, please contact your local emergency services or go to the "
            "nearest hospital emergency department immediately."
        )

    def _build_clarification_response(self, query: str) -> str:
        return (
            f'I would be glad to help with **"{query}"**. To give you the most relevant university guidance, '
            "could you share a little more detail?\n\n"
            "- Is this mainly about **academic planning/coursework**, **exam stress & time management**, "
            "**adjusting to university life**, or **booking a counselling/advising appointment**?\n"
            "- Are you looking for practical study strategies or specific support service contacts?"
        )

    def answer(self, user_query: str, use_ontology: bool = True) -> dict:
        onto_info = (
            self.ontology_engine.query_ontology(user_query)
            if use_ontology
            else {
                "matched_class": "Disabled (Plain RAG Baseline)",
                "is_crisis": False,
                "is_ambiguous": False,
                "matched_keywords": [],
                "concerns": [],
                "recommended_resources": [],
                "referral_services": [],
                "expanded_query": user_query,
            }
        )

        # 1. Safety / Crisis Gate
        if onto_info["is_crisis"]:
            return {
                "answer": self._build_crisis_response(onto_info),
                "ontology": onto_info,
                "retrieved_chunks": [],
                "status": "crisis_referral",
            }

        # 2. Ambiguity Clarification Gate
        if onto_info["is_ambiguous"]:
            return {
                "answer": self._build_clarification_response(user_query),
                "ontology": onto_info,
                "retrieved_chunks": [],
                "status": "clarification_requested",
            }

        # 3. Retrieval (Ontology-expanded vs. Raw Query)
        search_text = onto_info["expanded_query"] if use_ontology else user_query
        cat_filter = onto_info["matched_class"] if use_ontology else None
        chunks = self.retrieve_chunks(search_text, category_filter=cat_filter)

        # 4. Abstention Gate when Knowledge Base Lacks Reliable Evidence
        if not chunks:
            abstention_msg = (
                "I could not find reliable, verified information in the current university knowledge base to "
                "answer that question accurately. Rather than guessing institutional policies or procedures, "
                "I recommend contacting the **Academic Advising Office** or **Student Support Services** directly."
            )
            return {
                "answer": abstention_msg,
                "ontology": onto_info,
                "retrieved_chunks": [],
                "status": "insufficient_evidence",
            }

        # 5. Context Construction
        kb_context = "\n\n".join(
            f"[Source {i+1}: {c['source_file']} | Section: {c['section']} | Score: {c['score']}]\n"
            f"{c['content']}"
            for i, c in enumerate(chunks)
        )

        onto_context = "None (Plain RAG mode)."
        if use_ontology:
            res_txt = "; ".join(f"{r['title']} ({r['source']})" for r in onto_info["recommended_resources"]) or "None"
            ref_txt = "; ".join(f"{r['title']} - {r['contact']}" for r in onto_info["referral_services"]) or "None"
            onto_context = (
                f"Detected Concern Category: {onto_info['matched_class']}\n"
                f"Recommended Resources: {res_txt}\n"
                f"Appropriate Referral Pathways: {ref_txt}"
            )

        system_prompt = (
            "You are a supportive Undergraduate Student Counselling Support Assistant. "
            "You provide preliminary, informational guidance only—never psychological diagnosis, therapy, or medical advice.\n"
            "STRICT RULES:\n"
            "1. Base institutional facts and procedures ONLY on the RETRIEVED KNOWLEDGE BASE passages and ONTOLOGY GUIDANCE below.\n"
            "2. Clearly distinguish between retrieved institutional information (cite [Source X]) and general practical study/wellbeing tips.\n"
            "3. Never invent university phone numbers, email addresses, fees, or policies not present in the context.\n"
            "4. Include appropriate referral guidance when the student shows persistent distress or needs professional support."
        )

        human_prompt = (
            f"ONTOLOGY GUIDANCE:\n{onto_context}\n\n"
            f"RETRIEVED KNOWLEDGE BASE:\n{kb_context}\n\n"
            f"STUDENT QUESTION:\n{user_query}\n\n"
            "Provide a clear, empathetic, structured response with source citations."
        )

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])

        return {
            "answer": response.content,
            "ontology": onto_info,
            "retrieved_chunks": chunks,
            "status": "grounded_answer",
        }


if __name__ == "__main__":
    pipeline = CounsellingRAGPipeline()
    out = pipeline.answer("I am falling behind on coursework and feel overwhelmed before exams.")
    print("Status:", out["status"])
    print("Ontology Class:", out["ontology"]["matched_class"])
    print("\nAnswer:\n", out["answer"])
