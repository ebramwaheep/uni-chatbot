# UniGuide-UFE: Layout-Aware Multimodal RAG for Multilingual University Academic Advising & Campus Navigation

**Team Members:** Ebram Waheb • Saher Hani • Khaled Munzer • Mfoula Gildas • Youssef Emadeldin  
**Course:** TIC 331 — Artificial Intelligence (Département de Technologie de l'Informatique et des Communications, UFE)  
**Proposed & Supervised by:** Dr. Ahmed Magdy  
**Target Venue:** *IEEE 3SCEA2027 — Special Session SS3: Smart, Open & Sustainable Digital Learning Systems (Digital SOUL)*

---

## 1. Overview & Motivation

University institutional knowledge is fragmented across visually dense multi-column PDF brochures (some containing non-selectable vector/outlined glyphs), bilingual tabular room directories, and frequently updated web pages. Standard Retrieval-Augmented Generation (RAG) pipelines relying on stream-based PDF parsers (`pypdf`) and fixed-window character slicing fail silently on vectorized PDFs and scramble multi-column semester grids, inducing confident LLM hallucinations.

**UniGuide-UFE** introduces a **Hybrid Multimodal-Ingested Conversational RAG** system tailored for Université Française d'Égypte (UFE, El Shorouk Campus), supporting **English, Arabic, and French** queries with strict factual grounding and out-of-scope abstention.

---

## 2. Dataset Description & Statistics

The curated **UFE-206 Multi-Source Knowledge Corpus** integrates three heterogeneous data modalities across **22 official sources totaling 206 semantic sections (23,598 words)** embedded into 4,096-dimensional vectors (`qwen3-embedding-8b` via SovereignEG):

| Source Group | Modality | Origin | Sources | Semantic Chunks | Word Count | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Engineering Bachelor Brochures** | Multi-column PDFs (incl. 1 Vector PDF) | Official UFE Brochures | 6 | 74 | 4,129 | AI & Data Science, Architecture (0% selectable text), Cybersecurity, Embedded & Robotics, Mechanical & Mechatronics, Urban (4+1 EIVP) |
| **Other Bachelor Brochures** | Multi-column PDFs (incl. 1 Vector PDF) | Official UFE Brochures | 5 | 46 | 3,292 | Applied Languages, BUT Smart Energy, Digital Marketing, Economics & Management, Hospitality/Hotel Management (0% selectable text) |
| **Master's Degree Brochures** | Multi-column PDFs | Official UFE Brochures | 6 | 47 | 3,463 | Computer Networks & IoT (Le CNAM), Mechanical IVeM (UHA), European & Int'l Studies (USN), Heritage Management (UPS), LECCO (UMLP), Smart Buildings BI2E (CY Cergy) |
| **Campus Directory** | Bilingual Tabular (EN/AR) | Door Signs & 2026–27 Timetables | 1 | 9 | 2,170 | 55 verified rooms, labs & offices (Floors 0–2) |
| **Live `ufe.edu.eg` Sync** | HTML Tables & Web Text | `ufe.edu.eg` (31+ pages) | 4 | 30 | 10,544 | Admissions & tuition fees, scholarships, dorms, governance, programs |
| **Total** | **3 Modalities** | **22 Sources** | **22** | **206** | **23,598** | **4,096-D `qwen3-embedding-8b` vectors** |

---

## 3. System Architecture

```text
Offline / Periodic Ingestion (ingest.py & sync_website.py)
  ├── data/*.pdf (17 brochures) ─► Qwen3-VL Layout Transcription ─► data/extracted/*.md ──┐
  ├── ufe.edu.eg ────────────────► Sitemap + HTML Table Scraper ──► data/ufe_*.md ────────┼──► Semantic "## " Chunking
  └── Verified Campus Survey ─────────────────────────────────────► data/campus_directory.md┘         │
                                                                                                      ▼
                                                                      knowledge_base.json (206 × 4096-D qwen3-embedding-8b)

Online Conversational Inference (rag_engine.py, sovereign_client.py & app.py)
  Student Query (EN / AR / FR) + Chat History
       │
       ▼
  [1] Contextual Query Rewriter (SovereignEG/Qwen3.8-27B-FP8, resolves multi-turn coreferences)
       │
       ▼
  [2] Asymmetric Query Embedding (qwen3-embedding-8b with Instruct/Query prefix)
       │
       ▼
  [3] Degree-Aware Non-Exclusive Hybrid Router (Undergrad / Master's / Campus) + Cosine Similarity + Threshold Gate (τ = 0.35)
       │
       ▼
  [4] Grounded Low-Temperature Streaming Generation (SovereignEG/Qwen3.8-27B-FP8, T = 0.2, strict abstention)
```

---

## 4. Repository Structure

```text
uni-chatbot/
├── app.py                        # Streamlit conversational UI with live streaming & source inspector
├── sovereign_client.py           # SovereignEG OpenAI-compatible REST & SSE streaming client
├── rag_engine.py                 # Core retrieval, query rewriting, degree-aware hybrid routing & generation engine
├── ingest.py                     # Multimodal PDF-to-Markdown extractor + incremental vector builder
├── sync_website.py               # Automated ufe.edu.eg sitemap & HTML table updater
├── eval.py                       # Fast 25-case CI regression test suite
├── knowledge_base.json           # Pre-computed 206-chunk vector index (22 sources)
├── requirements.txt              # Python package specifications
├── run.bat                       # One-click Windows launcher for the Streamlit chatbot
├── update.bat                    # One-click Windows updater to sync ufe.edu.eg & rebuild vectors
├── .github/workflows/            # Monthly automated GitHub Actions sync workflow
├── data/
│   ├── *.pdf                     # 17 official UFE Bachelor's & Master's brochures
│   ├── extracted/*.md            # Inspectable VLM-transcribed Markdown per PDF
│   ├── campus_directory.md       # 55 verified El Shorouk campus rooms, labs & offices (EN/AR)
│   └── ufe_*.md                  # Structured ufe.edu.eg admissions, fees, programs & governance
└── research/
    ├── benchmark.py              # Reproducible 50-query × 4-model scientific benchmark & SVG plots
    ├── build_office_docs.py      # Reproducible generator for Word (.docx) & PowerPoint (.pptx) deliverables
    ├── results/                  # Empirical metrics (CSV/JSON) and publication figures
    ├── UFE_Research_Proposal.docx    # Deliverable: Formal Research Proposal (Word)
    ├── UFE_IEEE_Paper.docx           # Deliverable: IEEE Conference Paper (2-column Word)
    └── UFE_Presentation_Slides.pptx  # Deliverable: 12-Slide Defense Presentation Deck (PowerPoint)
```

---

## 5. Reproducibility Instructions

### Prerequisites
- Python 3.10+
- A `.env` file in the project root containing your SovereignEG API key:
  ```env
  SOVEREIGNEG_API_KEY=sk-your_api_key_here
  ```

### Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 1. Run the Chatbot Application
Double-click `run.bat` on Windows, or run:
```powershell
python -m streamlit run app.py
```

### 2. Reproduce Knowledge Base Ingestion
```powershell
# Fast incremental build (uses cached VLM Markdown & unchanged embeddings)
python ingest.py

# Full cold re-extraction from raw PDFs via Qwen3-VL on SovereignEG
python ingest.py --reextract --reembed

# Sync latest annual fees/programs from https://ufe.edu.eg/ and rebuild
python sync_website.py
```

### 3. Reproduce All Paper Experiments & Figures
```powershell
# Fast regression check
python eval.py

# Full 50-query × 4-model scientific benchmark (generates CSV, JSON logs, and SVG charts)
python -u research/benchmark.py
```
All quantitative tables and figures reported in the paper are written deterministically (`temperature = 0.0`) to `research/results/`.
