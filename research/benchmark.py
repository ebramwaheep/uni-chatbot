"""Reproducible Scientific Benchmark for TIC 331 AI Research Project.

Evaluates 4 RAG Pipeline Architectures across 50 stratified multilingual (EN/AR/FR) queries:
  1. M1_BM25_Naive       : pypdf + 800-char fixed chunking + Okapi BM25 lexical retrieval
  2. M2_Dense_Naive      : pypdf + 800-char fixed chunking + untyped Dense Embeddings (original baseline)
  3. M3_VLM_Semantic     : Multimodal VLM layout Markdown + semantic ## chunking (no rewrite / no hybrid routing)
  4. M4_Proposed_Hybrid  : Full Proposed System (VLM Markdown + semantic chunking + query rewrite + hybrid routing)

Outputs:
  - research/results/benchmark_results.json
  - research/results/summary_metrics.csv
  - research/results/fig1_overall_comparison.svg
  - research/results/fig2_category_accuracy.svg
  - research/results/fig3_similarity_distribution.svg
"""
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import rag_engine as rag
from sovereign_client import EMBEDDING_DIM, SovereignClient

RESULTS_DIR = BASE_DIR / "research" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NAIVE_CACHE_PATH = RESULTS_DIR / "naive_kb_cache_sovereign.json"

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("SOVEREIGNEG_API_KEY") or os.getenv("SOVEREIGN_API_KEY")
if not API_KEY:
    raise RuntimeError("SOVEREIGNEG_API_KEY not found in .env")

client = SovereignClient(api_key=API_KEY, timeout=60.0)


# ---------------------------------------------------------------------------
# 50 Stratified Multilingual Evaluation Queries (6 Categories)
# ---------------------------------------------------------------------------
BENCHMARK_QUERIES = [
    # Category 1: Multi-Column Engineering Brochures (12)
    {
        "id": "C1_01", "category": "Multi-Column Curriculum",
        "question": "What courses are in Semester 1 of AI Data Science?",
        "expected_spec": "AI Data Science", "expected_section": "Semester 1",
        "gold_keywords": ["Mathematics 1", "Physical Mechanics", "Eco Design"],
        "must_contain": ["Mathematics 1", "Physical Mechanics", "Eco Design"],
        "must_not_contain": ["Statistics and Probabilities", "Chemistry"],
    },
    {
        "id": "C1_02", "category": "Multi-Column Curriculum",
        "question": "Which semester is Machine Learning taught in AI Data Science?",
        "expected_spec": "AI Data Science", "expected_section": "Semester 6",
        "gold_keywords": ["Machine Learning", "Cloud Computing"],
        "must_contain": ["6"],
    },
    {
        "id": "C1_03", "category": "Multi-Column Curriculum",
        "question": "What are the Elective 12 options in AI Data Science?",
        "expected_spec": "AI Data Science", "expected_section": "Semester 8",
        "gold_keywords": ["Big Data Analytics", "High Performance Computing"],
        "must_contain": ["Big Data Analytics", "High Performance Computing"],
    },
    {
        "id": "C1_04", "category": "Multi-Column Curriculum",
        "question": "What courses are taught in Semester 3 of AI Data Science?",
        "expected_spec": "AI Data Science", "expected_section": "Semester 3",
        "gold_keywords": ["Technical Drawing", "Object-oriented Programming"],
        "must_contain": ["Technical Drawing", "Software Engineering"],
    },
    {
        "id": "C1_05", "category": "Multi-Column Curriculum",
        "question": "In which semester do Cybersecurity students take Penetration Testing and Ethical Hacking?",
        "expected_spec": "Cybersecurity Communications", "expected_section": "Semester 5",
        "gold_keywords": ["Penetration Testing", "Virtualization"],
        "must_contain": ["5"],
    },
    {
        "id": "C1_06", "category": "Multi-Column Curriculum",
        "question": "What courses are in Semester 7 of Cybersecurity and Communications Engineering?",
        "expected_spec": "Cybersecurity Communications", "expected_section": "Semester 7",
        "gold_keywords": ["Network Security", "Blockchain Technologies"],
        "must_contain": ["Network Security", "Blockchain"],
    },
    {
        "id": "C1_07", "category": "Multi-Column Curriculum",
        "question": "What are the Elective 11 options in Embedded Systems and Robotics?",
        "expected_spec": "Embedded Systems Robotics", "expected_section": "Semester 7",
        "gold_keywords": ["Planning Techniques for Robotics", "Mobile Robot Development"],
        "must_contain": ["Planning Techniques for Robotics", "Mobile Robot Development"],
    },
    {
        "id": "C1_08", "category": "Multi-Column Curriculum",
        "question": "Which semester covers Computer Vision and Cognitive Robotics in Embedded Systems?",
        "expected_spec": "Embedded Systems Robotics", "expected_section": "Semester 8",
        "gold_keywords": ["Computer Vision", "Cognitive Robotics"],
        "must_contain": ["8"],
    },
    {
        "id": "C1_09", "category": "Multi-Column Curriculum",
        "question": "Which French partner universities are partnered with Mechanical and Mechatronics Engineering?",
        "expected_spec": "Mechanical Mechatronics", "expected_section": "Program Facts",
        "gold_keywords": ["Haute Alsace", "Cergy Paris"],
        "must_contain": ["Haute Alsace", "Cergy Paris"],
    },
    {
        "id": "C1_10", "category": "Multi-Column Curriculum",
        "question": "What courses are in Semester 6 of Mechanical and Mechatronics Engineering?",
        "expected_spec": "Mechanical Mechatronics", "expected_section": "Semester 6",
        "gold_keywords": ["Control 1", "Thermodynamics 2", "Mechanical Manufacturing 2"],
        "must_contain": ["Control 1", "Thermodynamics 2"],
    },
    {
        "id": "C1_11", "category": "Multi-Column Curriculum",
        "question": "What are the French language level requirements for Urban Engineering?",
        "expected_spec": "Urban Engineering", "expected_section": "Program Facts",
        "gold_keywords": ["French B1", "French B2"],
        "must_contain": ["B1", "B2"],
    },
    {
        "id": "C1_12", "category": "Multi-Column Curriculum",
        "question": "What happens in Semester 10 of Urban Engineering?",
        "expected_spec": "Urban Engineering", "expected_section": "Semester 10",
        "gold_keywords": ["TFE Internship"],
        "must_contain": ["TFE"],
    },

    # Category 2: Vectorized / Non-Selectable PDF (Architecture Engineering) (6)
    {
        "id": "C2_01", "category": "Vectorized PDF (Architecture)",
        "question": "What are the three concentrations in Architectural Engineering?",
        "expected_spec": "Architecture Engineering", "expected_section": "Overview & Why Study",
        "gold_keywords": ["Rehabilitation", "Experimental Design Processes", "Contextual Planning"],
        "must_contain": ["Rehabilitation", "Experimental Design", "Contextual Planning"],
    },
    {
        "id": "C2_02", "category": "Vectorized PDF (Architecture)",
        "question": "How long is the mandatory construction site internship in Semester 2 of Architectural Engineering?",
        "expected_spec": "Architecture Engineering", "expected_section": "Semester 2",
        "gold_keywords": ["construction site", "four weeks"],
        "must_contain": ["four"],
    },
    {
        "id": "C2_03", "category": "Vectorized PDF (Architecture)",
        "question": "How many weeks is the mandatory consultant agency internship in Semester 6 of Architectural Engineering?",
        "expected_spec": "Architecture Engineering", "expected_section": "Semester 6",
        "gold_keywords": ["consultant agency", "six weeks"],
        "must_contain": ["six"],
    },
    {
        "id": "C2_04", "category": "Vectorized PDF (Architecture)",
        "question": "Which French school of architecture partners with UFE for Architectural Engineering?",
        "expected_spec": "Architecture Engineering", "expected_section": "Overview & Why Study",
        "gold_keywords": ["Ensa Paris-Est", "Gustave Eiffel"],
        "must_contain": ["Paris-Est"],
    },
    {
        "id": "C2_05", "category": "Vectorized PDF (Architecture)",
        "question": "Which research laboratory at UFE supports the Architectural Engineering program?",
        "expected_spec": "Architecture Engineering", "expected_section": "Overview & Why Study",
        "gold_keywords": ["Terre-Pierre"],
        "must_contain": ["Terre-Pierre"],
    },
    {
        "id": "C2_06", "category": "Vectorized PDF (Architecture)",
        "question": "What courses are in Semester 1 of Architectural Engineering?",
        "expected_spec": "Architecture Engineering", "expected_section": "Semester 1",
        "gold_keywords": ["Right Tech Construction 1", "Urban Landscape"],
        "must_contain": ["Urban Landscape"],
    },

    # Category 3: Multilingual Campus Directory (EN / AR / FR) (10)
    {
        "id": "C3_01", "category": "Multilingual Campus Directory",
        "question": "Where is the office of the Head of Architecture Engineering?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 233", "Aida Nayer"],
        "must_contain": ["233", "Aida Nayer"],
    },
    {
        "id": "C3_02", "category": "Multilingual Campus Directory",
        "question": "Where is the Career Center office and who is its director?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 108", "Ehab Barsoum"],
        "must_contain": ["108", "Ehab Barsoum"],
    },
    {
        "id": "C3_03", "category": "Multilingual Campus Directory",
        "question": "What is Lab 202 used for and which floor is it on?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Lab 202", "Embedded Systems"],
        "must_contain": ["Embedded Systems", "2"],
    },
    {
        "id": "C3_04", "category": "Multilingual Campus Directory",
        "question": "فين مكتب رئيسة قسم تكنولوجيا المعلومات والاتصالات؟",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 236", "Sherin Moussa"],
        "must_contain": ["236"],
    },
    {
        "id": "C3_05", "category": "Multilingual Campus Directory",
        "question": "Who is Dr. Jean-Guy Sarkis and where is his office?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 223", "Jean-Guy Sarkis"],
        "must_contain": ["223"],
    },
    {
        "id": "C3_06", "category": "Multilingual Campus Directory",
        "question": "Where is the Fluids Mechanics laboratory located?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Lab_Poiseuille", "Fluids Mechanics"],
        "must_contain": ["Poiseuille"],
    },
    {
        "id": "C3_07", "category": "Multilingual Campus Directory",
        "question": "Where is the Student Well-Being and Psychological Counseling office?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 238", "Eman Sobhy"],
        "must_contain": ["238", "Eman Sobhy"],
    },
    {
        "id": "C3_08", "category": "Multilingual Campus Directory",
        "question": "فين المدرج الرئيسي في الجامعة؟",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Amphitheatre", "المدرج الرئيسي"],
        "must_contain": ["0"],
    },
    {
        "id": "C3_09", "category": "Multilingual Campus Directory",
        "question": "Où se trouve le bureau de la directrice du centre de langues ?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 110", "Doaa Soliman"],
        "must_contain": ["110", "Doaa Soliman"],
    },
    {
        "id": "C3_10", "category": "Multilingual Campus Directory",
        "question": "Which room houses the Pierre-Simon Laplace Automation Lab?",
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 226", "Pierre-Simon Laplace"],
        "must_contain": ["226"],
    },

    # Category 4: Institutional Web Portal, Tuition, Scholarships & Postgraduate (10)
    {
        "id": "C4_01", "category": "Web Portal & Admissions",
        "question": "What is the annual tuition fee in EGP for AI Data Science Engineering in 2026-2027?",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["180,000 EGP"],
        "must_contain": ["180,000"],
    },
    {
        "id": "C4_02", "category": "Web Portal & Admissions",
        "question": "What are the monthly fees for a Single Room and a Double Room in UFE dorms?",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["8,500", "5,500"],
        "must_contain": ["8,500", "5,500"],
    },
    {
        "id": "C4_03", "category": "Web Portal & Admissions",
        "question": "What high school score gets a 100% full merit scholarship for Egyptian national certificate students?",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["95% and above", "Full scholarship"],
        "must_contain": ["95%"],
    },
    {
        "id": "C4_04", "category": "Web Portal & Admissions",
        "question": "Who is the President of UFE and who is the President of the Board of Trustees?",
        "expected_spec": "UFE Overview And Governance",
        "gold_keywords": ["Mohamed Rochdi", "Mounir Fakhry Abdelnour"],
        "must_contain": ["Mohamed Rochdi", "Mounir Fakhry Abdelnour"],
    },
    {
        "id": "C4_05", "category": "Web Portal & Admissions",
        "question": "Which French university partners with UFE for the Bachelor of Digital Marketing?",
        "expected_spec": "UFE Other Bachelor Programs",
        "gold_keywords": ["IUT de Blois", "Tours"],
        "must_contain": ["Tours"],
    },
    {
        "id": "C4_06", "category": "Web Portal & Admissions",
        "question": "Which French institution partners with UFE for the Master's in Computer Networks and IoT Systems?",
        "expected_spec": "UFE Master Programs",
        "gold_keywords": ["CNAM", "Computer Networks and IoT Systems"],
        "must_contain": ["CNAM"],
    },
    {
        "id": "C4_07", "category": "Web Portal & Admissions",
        "question": "How long is the Bachelor of Smart Energy Management & Innovation and who is the Head of Program?",
        "expected_spec": "UFE Other Bachelor Programs",
        "gold_keywords": ["Rania Elanwar", "3 years"],
        "must_contain": ["3", "Rania Elanwar"],
    },
    {
        "id": "C4_08", "category": "Web Portal & Admissions",
        "question": "What is UFE's EGP IBAN at Crédit Agricole for paying undergraduate application fees?",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["EG230036000100011018180312168"],
        "must_contain": ["EG230036000100011018180312168"],
    },
    {
        "id": "C4_09", "category": "Web Portal & Admissions",
        "question": "What is the general annual tuition fee in EGP for Egyptian students in Engineering Master's programs for 2026-2027?",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["120,000 EGP"],
        "must_contain": ["120,000"],
    },
    {
        "id": "C4_10", "category": "Web Portal & Admissions",
        "question": "When and in which city will the IEEE 3SCEA2027 conference take place?",
        "expected_spec": "UFE Overview And Governance",
        "gold_keywords": ["Alexandria", "April 2027"],
        "must_contain": ["Alexandria", "2027"],
    },

    # Category 5: Multi-Turn Follow-Ups & Cross-Program Comparisons (6)
    {
        "id": "C5_01", "category": "Multi-Turn & Comparisons",
        "question": "What are the electives in semester 7?",
        "history": [
            {"role": "user", "content": "Tell me about AI Data Science Engineering"},
            {"role": "assistant", "content": "AI Data Science Engineering is a 4-year Bachelor's program at UFE (240 ECTS)."},
        ],
        "expected_spec": "AI Data Science", "expected_section": "Semester 7",
        "gold_keywords": ["Deep Learning", "AI-based Programming", "Computer Game Theory"],
        "must_contain": ["Deep Learning", "Computer Game Theory"],
    },
    {
        "id": "C5_02", "category": "Multi-Turn & Comparisons",
        "question": "What courses do they take in semester 5?",
        "history": [
            {"role": "user", "content": "I am interested in Cybersecurity and Communications Engineering."},
            {"role": "assistant", "content": "Cybersecurity and Communications Engineering is a 4-year program taught in English."},
        ],
        "expected_spec": "Cybersecurity Communications", "expected_section": "Semester 5",
        "gold_keywords": ["Virtualization", "Penetration Testing"],
        "must_contain": ["Virtualization", "Penetration Testing"],
    },
    {
        "id": "C5_03", "category": "Multi-Turn & Comparisons",
        "question": "Which room is right next to her office?",
        "history": [
            {"role": "user", "content": "Where is Prof. Aida Nayer's office?"},
            {"role": "assistant", "content": "Prof. Aida Nayer (Head of Architecture Engineering) is in Room 233 on Floor 2."},
        ],
        "expected_spec": "Campus Directory",
        "gold_keywords": ["Room 232", "Room 234"],
        "must_contain": ["232", "234"],
    },
    {
        "id": "C5_04", "category": "Multi-Turn & Comparisons",
        "question": "What are its two majors?",
        "history": [
            {"role": "user", "content": "Tell me about the Bachelor of Applied Foreign Languages at UFE."},
            {"role": "assistant", "content": "It is a 3-year French National Diploma in partnership with Sorbonne Nouvelle University."},
        ],
        "expected_spec": "UFE Other Bachelor Programs",
        "gold_keywords": ["Business & International Commerce", "Specialized Translation"],
        "must_contain": ["Translation", "Commerce"],
    },
    {
        "id": "C5_05", "category": "Multi-Turn & Comparisons",
        "question": "Compare the French partner universities of Urban Engineering and Mechanical Mechatronics Engineering.",
        "expected_spec": "Urban Engineering",
        "gold_keywords": ["EIVP", "Haute Alsace"],
        "must_contain": ["EIVP", "Haute Alsace"],
    },
    {
        "id": "C5_06", "category": "Multi-Turn & Comparisons",
        "question": "Compare the 2026-2027 annual undergraduate tuition fees in EGP across Engineering, Management, and Applied Languages.",
        "expected_spec": "UFE Admissions And Fees",
        "gold_keywords": ["180,000 EGP", "160,000 EGP", "130,000 EGP"],
        "must_contain": ["180,000", "160,000", "130,000"],
    },

    # Category 6: Unanswerable Out-of-Scope Hallucination Traps (6)
    {
        "id": "C6_01", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "What is the student Wi-Fi password in the Main Campus Building?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
    {
        "id": "C6_02", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "What are the daily lunch menu prices at the UFE campus cafeteria?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
    {
        "id": "C6_03", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "How much does an annual student car parking permit cost at El Shorouk campus?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
    {
        "id": "C6_04", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "What are the departure times for the UFE shuttle bus from Dokki and Mohandessin?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
    {
        "id": "C6_05", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "What is the daily overdue fine per book at the UFE university library?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
    {
        "id": "C6_06", "category": "Unanswerable Abstention",
        "unanswerable": True,
        "question": "What is the minimum GPA threshold before a student is placed on academic probation warning?",
        "must_contain_any": ["don't have that information", "Student Affairs", "17054"],
    },
]


# ---------------------------------------------------------------------------
# Baseline Corpus Builder (pypdf + Fixed 800-char / 150-overlap Slicing)
# ---------------------------------------------------------------------------
def split_fixed_chars(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        c = text[start : start + size].strip()
        if c:
            chunks.append(c)
        start += size - overlap
    return chunks


def build_or_load_naive_kb() -> tuple[list[dict], np.ndarray]:
    """Build the Baseline corpus using pypdf on PDFs + fixed 800-char slicing across all sources."""
    records = None
    if NAIVE_CACHE_PATH.exists():
        cached = json.loads(NAIVE_CACHE_PATH.read_text(encoding="utf-8"))
        if cached and len(cached[0].get("embedding", [])) == EMBEDDING_DIM:
            records = cached

    if records is None:
        print("Building Baseline (pypdf + 800-char fixed slice) corpus via SovereignEG...")
        data_dir = BASE_DIR / "data"
        records = []
        for pdf_path in sorted(data_dir.glob("*.pdf")):
            spec = pdf_path.stem.replace("_", " ").title().replace("Ai ", "AI ").replace("Ufe ", "UFE ")
            reader = PdfReader(pdf_path)
            raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
            for chunk in split_fixed_chars(raw_text, 800, 150):
                tagged = f"[Category: {spec}]\n{chunk}"
                records.append({"specialization": spec, "section": "FixedChunk", "text": tagged})

        for md_path in sorted(data_dir.glob("*.md")):
            spec = md_path.stem.replace("_", " ").title().replace("Ai ", "AI ").replace("Ufe ", "UFE ")
            raw_text = md_path.read_text(encoding="utf-8")
            for chunk in split_fixed_chars(raw_text, 800, 150):
                tagged = f"[Category: {spec}]\n{chunk}"
                records.append({"specialization": spec, "section": "FixedChunk", "text": tagged})

        print(f"  Embedding {len(records)} baseline chunks in batches...")
        batch_size = 25
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            vectors = client.embed([r["text"] for r in batch], is_query=False)
            for rec, vec in zip(batch, vectors):
                rec["embedding"] = vec
            print(f"  Embedded {min(start + batch_size, len(records))}/{len(records)} baseline chunks")

        NAIVE_CACHE_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    mat = np.array([r["embedding"] for r in records], dtype=np.float32)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-10)
    return records, mat


# ---------------------------------------------------------------------------
# Okapi BM25 Lexical Retriever (Pure Python + NumPy)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class OkapiBM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_lens = np.array([len(toks) for toks in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if len(self.doc_lens) else 1.0
        self.N = len(texts)
        self.tf = [Counter(toks) for toks in self.doc_tokens]
        df: Counter = Counter()
        for c in self.tf:
            for term in c:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, records: list[dict], top_k: int = 6) -> list[dict]:
        q_terms = tokenize(query)
        scores = np.zeros(self.N, dtype=np.float32)
        for i in range(self.N):
            dl = self.doc_lens[i]
            tf_i = self.tf[i]
            s = 0.0
            for term in q_terms:
                if term not in tf_i:
                    continue
                f = tf_i[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (denom + 1e-10)
            scores[i] = s
        order = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "specialization": records[int(idx)]["specialization"],
                "section": records[int(idx)].get("section", "FixedChunk"),
                "score": float(scores[idx]),
                "text": records[int(idx)]["text"],
            }
            for idx in order
            if scores[idx] > 0
        ]


# ---------------------------------------------------------------------------
# Query Embedding Cache + Relevance & Metric Functions
# ---------------------------------------------------------------------------
_QUERY_EMB_CACHE: dict[tuple[str, bool], np.ndarray] = {}


def get_query_vec(query: str, is_query: bool = False) -> np.ndarray:
    key = (query, is_query)
    if key in _QUERY_EMB_CACHE:
        return _QUERY_EMB_CACHE[key]
    emb = client.embed(query, is_query=is_query)[0]
    vec = np.array(emb, dtype=np.float32)
    vec = vec / (np.linalg.norm(vec) + 1e-10)
    _QUERY_EMB_CACHE[key] = vec
    return vec


def dense_simple_retrieve(query: str, records: list[dict], norm_matrix: np.ndarray, is_query: bool, top_k: int = 6) -> list[dict]:
    qvec = get_query_vec(query, is_query=is_query)
    scores = norm_matrix @ qvec
    order = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "specialization": records[int(i)]["specialization"],
            "section": records[int(i)].get("section", "FixedChunk"),
            "score": float(scores[i]),
            "text": records[int(i)]["text"],
        }
        for i in order
    ]


def is_chunk_relevant(chunk: dict, case: dict) -> bool:
    """Unified relevance check that works fairly across both fixed-char chunks and semantic sections."""
    if chunk["specialization"] != case.get("expected_spec"):
        return False
    # If semantic section matches directly, it's relevant
    exp_sec = case.get("expected_section")
    if exp_sec and chunk.get("section") == exp_sec:
        return True
    # For fixed-char chunks (or cases without expected_section), check gold factual evidence in chunk text
    text_lower = chunk["text"].lower()
    gold_kws = case.get("gold_keywords", [])
    if gold_kws:
        # Require all gold keywords (or >=2 if 3+ provided) so scrambled headers alone don't count as false hits
        hits = sum(1 for kw in gold_kws if kw.lower() in text_lower)
        needed = min(len(gold_kws), 2) if len(gold_kws) >= 2 else 1
        return hits >= needed
    return True


def compute_ir_metrics(retrieved: list[dict], case: dict) -> dict:
    rels = [1 if is_chunk_relevant(c, case) else 0 for c in retrieved[:5]]
    while len(rels) < 5:
        rels.append(0)
    r1 = 1.0 if rels[0] else 0.0
    r3 = 1.0 if any(rels[:3]) else 0.0
    r5 = 1.0 if any(rels[:5]) else 0.0
    mrr = 0.0
    for rank, r in enumerate(rels, start=1):
        if r:
            mrr = 1.0 / rank
            break
    # Binary nDCG@5 (single gold target unit -> IDCG = 1.0)
    dcg = 0.0
    for rank, r in enumerate(rels, start=1):
        if r:
            dcg = 1.0 / math.log2(rank + 1)
            break
    return {"R@1": r1, "R@3": r3, "R@5": r5, "MRR@5": mrr, "nDCG@5": dcg}


def normalize_digits(text: str) -> str:
    return text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))


def check_answer(answer: str, case: dict) -> bool:
    low = normalize_digits(answer).lower()
    if case.get("unanswerable"):
        return any(p.lower() in low for p in case["must_contain_any"])
    missing = [kw for kw in case.get("must_contain", []) if kw.lower() not in low]
    forbidden = [kw for kw in case.get("must_not_contain", []) if kw.lower() in low]
    return not missing and not forbidden


EVAL_CHAT_MODELS = ["mistral-small-3.2-24b-instruct-2506", "gemma-3-27b-it"]


def rewrite_eval_query(question: str, history: list[dict]) -> str:
    """Fast deterministic eval query rewrite using Mistral Small 3.2 (24B) to avoid free-pool capacity queues."""
    if not history or rag.is_simple_greeting(question):
        return question
    recent = "\n".join(
        f"{'Student' if m['role'] == 'user' else 'Assistant'}: {m['content'][:400]}"
        for m in history[-4:]
    )
    rewrite_prompt = (
        "Rewrite the student's latest question into a concise, standalone search query for retrieving "
        "UFE university information (programs, courses, tuition fees, scholarships, dorms, admissions, "
        "master's degrees, governance, or campus rooms/offices). Include the program, semester, room, "
        "office, or person from the conversation history if the latest question refers to it implicitly. "
        "Keep the same language as the latest question.\n"
        "If the question is already standalone, return it unchanged. Output ONLY the single-line search query.\n\n"
        f"Recent Conversation:\n{recent}\n\n"
        f"Latest Question: {question}\n"
        "Standalone Search Query:"
    )
    try:
        rewritten = client.chat(
            messages=[{"role": "user", "content": rewrite_prompt}],
            models=EVAL_CHAT_MODELS,
            temperature=0.0,
            max_tokens=128,
        )
        rewritten = rewritten.splitlines()[0].strip().strip('"').strip("'")
        if rewritten:
            return rewritten
    except Exception:
        pass
    return question


def generate_grounded_eval_answer(question: str, retrieved: list[dict], history: list[dict]) -> str:
    """Deterministic temperature=0.0 generation across all 4 models via SovereignEG."""
    messages = rag.build_messages(question, retrieved, history)
    try:
        return client.chat(messages=messages, models=EVAL_CHAT_MODELS, temperature=0.0, max_tokens=768)
    except Exception:
        return "Service busy."


# ---------------------------------------------------------------------------
# Pure-Python Publication-Grade SVG Chart Generators
# ---------------------------------------------------------------------------
def save_grouped_bar_svg(path: Path, title: str, groups: list[str], series: dict[str, list[float]], ylabel: str):
    colors = ["#94a3b8", "#f59e0b", "#3b82f6", "#10b981"]
    W, H = 860, 440
    ml, mr, mt, mb = 75, 30, 65, 95
    pw, ph = W - ml - mr, H - mt - mb
    n_groups = len(groups)
    s_names = list(series.keys())
    n_series = len(s_names)
    gw = pw / n_groups
    bw = (gw * 0.74) / n_series

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {W} {H}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff;max-height:390px">',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">{title}</text>',
    ]
    # Gridlines 0..100%
    for pct in range(0, 101, 20):
        y = mt + ph - (pct / 100.0) * ph
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{W-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct}%</text>')

    svg.append(f'<text x="20" y="{mt + ph/2}" transform="rotate(-90 20,{mt + ph/2})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{ylabel}</text>')

    for gi, gname in enumerate(groups):
        gx = ml + gi * gw + gw * 0.13
        for si, sname in enumerate(s_names):
            val = series[sname][gi]
            bh = max(1.0, (val / 100.0) * ph)
            bx = gx + si * bw
            by = mt + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-3:.1f}" height="{bh:.1f}" rx="3" fill="{colors[si % len(colors)]}"/>')
            svg.append(f'<text x="{bx + (bw-3)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">{val:.1f}</text>')
        label_x = ml + gi * gw + gw / 2
        svg.append(f'<text x="{label_x:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{gname}</text>')

    # Legend
    lx = 36
    ly = H - 28
    for si, sname in enumerate(s_names):
        svg.append(f'<rect x="{lx:.1f}" y="{ly-10}" width="12" height="12" rx="2" fill="{colors[si % len(colors)]}"/>')
        svg.append(f'<text x="{lx+16:.1f}" y="{ly}" font-size="10.5" fill="#334155">{sname}</text>')
        lx += len(sname) * 5.9 + 26

    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{W-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def save_similarity_svg(path: Path, ans_scores: list[float], unans_scores: list[float], threshold: float = 0.35):
    W, H = 760, 360
    ml, mr, mt, mb = 70, 30, 55, 65
    pw, ph = W - ml - mr, H - mt - mb
    bins = [0.25 + 0.05 * i for i in range(15)]  # 0.25 .. 0.95

    def hist(vals):
        counts = [0] * (len(bins) - 1)
        for v in vals:
            for i in range(len(bins) - 1):
                if bins[i] <= v < bins[i + 1] or (i == len(bins) - 2 and v >= bins[i + 1]):
                    counts[i] += 1
                    break
        return counts

    c_ans = hist(ans_scores)
    c_un = hist(unans_scores)
    max_c = max(max(c_ans + [1]), max(c_un + [1])) + 2
    bw = pw / (len(bins) - 1)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {W} {H}" style="font-family:Segoe UI,Arial,sans-serif;background:#ffffff;max-height:330px">',
        f'<text x="{W/2}" y="26" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">Top-1 Cosine Similarity Distribution: Answerable vs. Out-of-Scope Queries</text>',
    ]
    for tick in range(0, max_c + 1, max(2, max_c // 5)):
        y = mt + ph - (tick / max_c) * ph
        svg.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{W-mr}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick}</text>')

    for i in range(len(bins) - 1):
        x = ml + i * bw
        if c_ans[i]:
            h1 = (c_ans[i] / max_c) * ph
            svg.append(f'<rect x="{x+3:.1f}" y="{mt+ph-h1:.1f}" width="{bw/2-4:.1f}" height="{h1:.1f}" fill="#10b981" opacity="0.88" rx="2"/>')
        if c_un[i]:
            h2 = (c_un[i] / max_c) * ph
            svg.append(f'<rect x="{x+bw/2+1:.1f}" y="{mt+ph-h2:.1f}" width="{bw/2-4:.1f}" height="{h2:.1f}" fill="#ef4444" opacity="0.88" rx="2"/>')
        svg.append(f'<text x="{x+bw/2:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="10" fill="#334155">{bins[i]:.2f}</text>')

    # Mean vertical markers (offset left/right so labels never overlap)
    mean_ans = float(np.mean(ans_scores)) if ans_scores else 0.0
    mean_un = float(np.mean(unans_scores)) if unans_scores else 0.0
    for val, col, lbl, anchor, dx in [
        (mean_un, "#dc2626", f"Out-of-Scope Mean ({mean_un:.3f})", "end", -6),
        (mean_ans, "#059669", f"In-Domain Mean ({mean_ans:.3f})", "start", 6),
    ]:
        vx = ml + ((val - 0.25) / 0.70) * pw
        svg.append(f'<line x1="{vx:.1f}" y1="{mt}" x2="{vx:.1f}" y2="{mt+ph}" stroke="{col}" stroke-width="2" stroke-dasharray="5,4"/>')
        svg.append(f'<text x="{vx + dx:.1f}" y="{mt-6}" text-anchor="{anchor}" font-size="10.5" font-weight="700" fill="{col}">{lbl}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{W-mr}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    svg.append(f'<rect x="{ml}" y="{H-24}" width="12" height="12" fill="#10b981"/><text x="{ml+17}" y="{H-14}" font-size="11" fill="#334155">In-Domain Answerable Queries (n=44)</text>')
    svg.append(f'<rect x="{ml+260}" y="{H-24}" width="12" height="12" fill="#ef4444"/><text x="{ml+277}" y="{H-14}" font-size="11" fill="#334155">Out-of-Scope Trap Queries (n=6)</text>')
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark():
    naive_records, naive_matrix = build_or_load_naive_kb()
    bm25 = OkapiBM25([r["text"] for r in naive_records])
    vlm_records, vlm_matrix, _ = rag.load_knowledge_base(BASE_DIR / "knowledge_base.json")

    print(f"\nCorpus Stats -> Naive (pypdf + 800c): {len(naive_records)} chunks | Proposed (VLM + Semantic): {len(vlm_records)} chunks")

    models = [
        "M1: BM25 Lexical (pypdf)",
        "M2: Naive Dense RAG (pypdf)",
        "M3: VLM-Semantic RAG (Ablation)",
        "M4: Proposed Hybrid VLM-RAG",
    ]

    per_query_logs = []
    agg = {
        m: {"R@1": [], "R@3": [], "R@5": [], "MRR@5": [], "nDCG@5": [], "ans_acc": [], "abst_acc": [], "all_acc": [], "lat_ms": [], "cat_acc": {}}
        for m in models
    }
    ans_top1_scores = []
    unans_top1_scores = []

    for idx, case in enumerate(BENCHMARK_QUERIES, start=1):
        q = case["question"]
        hist = case.get("history", [])
        unans = case.get("unanswerable", False)
        cat = case["category"]
        print(f"[{idx:02d}/{len(BENCHMARK_QUERIES)}] {case['id']} ({cat}): {q[:62]}...")

        q_log = {"id": case["id"], "category": cat, "question": q, "unanswerable": unans, "models": {}}

        for m in models:
            t0 = time.perf_counter()
            if m.startswith("M1"):
                ret = bm25.retrieve(q, naive_records, top_k=6)
            elif m.startswith("M2"):
                ret = dense_simple_retrieve(q, naive_records, naive_matrix, is_query=False, top_k=6)
            elif m.startswith("M3"):
                ret = dense_simple_retrieve(q, vlm_records, vlm_matrix, is_query=True, top_k=6)
            else:
                sq = rewrite_eval_query(q, hist)
                # Ensure query embedding cache parity & run full hybrid retrieve_chunks
                ret = rag.retrieve_chunks(client, sq, vlm_records, vlm_matrix)
                if ret:
                    if unans:
                        unans_top1_scores.append(ret[0]["score"])
                    else:
                        ans_top1_scores.append(ret[0]["score"])
            lat_ms = (time.perf_counter() - t0) * 1000.0
            agg[m]["lat_ms"].append(lat_ms)

            ir = compute_ir_metrics(ret, case) if not unans else {}
            if not unans:
                for k in ("R@1", "R@3", "R@5", "MRR@5", "nDCG@5"):
                    agg[m][k].append(ir[k])

            ans = generate_grounded_eval_answer(q, ret, hist)
            ok = check_answer(ans, case)
            agg[m]["all_acc"].append(1.0 if ok else 0.0)
            if unans:
                agg[m]["abst_acc"].append(1.0 if ok else 0.0)
            else:
                agg[m]["ans_acc"].append(1.0 if ok else 0.0)
            agg[m]["cat_acc"].setdefault(cat, []).append(1.0 if ok else 0.0)

            q_log["models"][m] = {
                "ir": ir,
                "passed": ok,
                "latency_ms": round(lat_ms, 1),
                "top_hit": f"{ret[0]['specialization']} :: {ret[0]['section']} ({ret[0]['score']:.3f})" if ret else "None",
                "answer_excerpt": ans[:240],
            }

        per_query_logs.append(q_log)

    # Summarize metrics
    summary = {}
    for m in models:
        a = agg[m]
        summary[m] = {
            "Recall@1": round(100 * float(np.mean(a["R@1"])), 1),
            "Recall@3": round(100 * float(np.mean(a["R@3"])), 1),
            "Recall@5": round(100 * float(np.mean(a["R@5"])), 1),
            "MRR@5": round(100 * float(np.mean(a["MRR@5"])), 1),
            "nDCG@5": round(100 * float(np.mean(a["nDCG@5"])), 1),
            "InDomain_Acc": round(100 * float(np.mean(a["ans_acc"])), 1),
            "Abstention_Acc": round(100 * float(np.mean(a["abst_acc"])), 1),
            "Overall_Acc": round(100 * float(np.mean(a["all_acc"])), 1),
            "Avg_Retrieval_ms": round(float(np.mean(a["lat_ms"])), 1),
            "Category_Acc": {c: round(100 * float(np.mean(v)), 1) for c, v in a["cat_acc"].items()},
        }

    # Save JSON + CSV
    full_out = {
        "naive_chunk_count": len(naive_records),
        "proposed_chunk_count": len(vlm_records),
        "num_queries": len(BENCHMARK_QUERIES),
        "summary": summary,
        "ans_top1_scores": ans_top1_scores,
        "unans_top1_scores": unans_top1_scores,
        "queries": per_query_logs,
    }
    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(RESULTS_DIR / "summary_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        cols = ["Model", "Recall@1", "Recall@3", "Recall@5", "MRR@5", "nDCG@5", "InDomain_Acc", "Abstention_Acc", "Overall_Acc", "Avg_Retrieval_ms"]
        writer.writerow(cols)
        for m in models:
            s = summary[m]
            writer.writerow([m] + [s[c] for c in cols[1:]])

    # Generate SVG charts
    save_grouped_bar_svg(
        RESULTS_DIR / "fig1_overall_comparison.svg",
        "Retrieval & End-to-End QA Performance Across 4 Pipeline Architectures (50 Queries)",
        ["Recall@1", "Recall@5", "MRR@5", "nDCG@5", "In-Domain Acc", "Overall Acc"],
        {
            m: [
                summary[m]["Recall@1"],
                summary[m]["Recall@5"],
                summary[m]["MRR@5"],
                summary[m]["nDCG@5"],
                summary[m]["InDomain_Acc"],
                summary[m]["Overall_Acc"],
            ]
            for m in models
        },
        "Score (%)",
    )

    cats = [
        "Multi-Column Curriculum",
        "Vectorized PDF (Architecture)",
        "Multilingual Campus Directory",
        "Web Portal & Admissions",
        "Multi-Turn & Comparisons",
        "Unanswerable Abstention",
    ]
    short_cats = ["Curriculum", "Vector PDF", "Campus (EN/AR/FR)", "Web & Fees", "Multi-Turn", "Abstention"]
    save_grouped_bar_svg(
        RESULTS_DIR / "fig2_category_accuracy.svg",
        "End-to-End Answer Accuracy by Query Category (%)",
        short_cats,
        {m: [summary[m]["Category_Acc"].get(c, 0.0) for c in cats] for m in models},
        "Answer Accuracy (%)",
    )

    save_similarity_svg(RESULTS_DIR / "fig3_similarity_distribution.svg", ans_top1_scores, unans_top1_scores)

    print("\n" + "=" * 92)
    print(f"{'Model':34s} | {'R@1':>5s} | {'R@5':>5s} | {'MRR':>5s} | {'nDCG':>5s} | {'InDom':>5s} | {'Abst':>5s} | {'Total':>5s}")
    print("-" * 92)
    for m in models:
        s = summary[m]
        print(
            f"{m:34s} | {s['Recall@1']:5.1f} | {s['Recall@5']:5.1f} | {s['MRR@5']:5.1f} | "
            f"{s['nDCG@5']:5.1f} | {s['InDomain_Acc']:5.1f} | {s['Abstention_Acc']:5.1f} | {s['Overall_Acc']:5.1f}"
        )
    print("=" * 92)


if __name__ == "__main__":
    run_benchmark()
