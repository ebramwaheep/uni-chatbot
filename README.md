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

The curated **UFE-113 Multi-Source Knowledge Corpus** integrates three heterogeneous data modalities totaling **113 semantic sections (11,593 words)** embedded into 4,096-dimensional vectors (`qwen3-embedding-8b` via SovereignEG):

| Source Category | Modality | Origin | Semantic Chunks | Word Count | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `AI Data Science` | 2-page 3-col PDF | Official UFE Brochure | 12 | 673 | 8 semesters, 240 ECTS |
| `Architecture Engineering` | 2-page 2-col **Vector PDF** | Official UFE Brochure | 12 | 701 | 0% selectable text in `pypdf`; recovered via VLM |
| `Cybersecurity Communications` | 2-page 3-col PDF | Official UFE Brochure | 12 | 682 | 8 semesters, 240 ECTS |
| `Embedded Systems Robotics` | 2-page 3-col PDF | Official UFE Brochure | 12 | 641 | 8 semesters, 240 ECTS |
| `Mechanical Mechatronics` | 2-page 2-col PDF | Official UFE Brochure | 12 | 569 | 8 semesters, 240 ECTS |
| `Urban Engineering` | 2-page 2-col PDF | Official UFE Brochure | 14 | 887 | 10 semesters (4+1 CTI EIVP dual degree) |
| `Campus Directory` | Bilingual Tabular (EN/AR) | Door Signs & 2026–27 Timetables | 9 | 2,170 | 55 verified rooms, labs & offices (Floors 0–2) |
| `UFE Admissions And Fees` | HTML Tables & Web Text | `ufe.edu.eg` (6 pages) | 8 | 1,784 | 2026–27 tuition, dorms, scholarships, CECRL, IBANs |
| `UFE Master Programs` | Web Program Pages | `ufe.edu.eg` (7 pages) | 8 | 1,094 | All 7 French-partner Master's degrees |
| `UFE Other Bachelor Programs` | Web Program Pages | `ufe.edu.eg` (6 pages) | 7 | 990 | Business, Hospitality, Marketing, BIDA, LEA, Smart Energy |
| `UFE Overview And Governance` | Web Pages | `ufe.edu.eg` (12 pages) | 7 | 1,402 | Mission, Vision 2030, Presidency, Board of Trustees, 3SCEA2027 |
| **Total** | **3 Modalities** | **11 Sources** | **113** | **11,593** | **4,096-D `qwen3-embedding-8b` vectors** |

---

## 3. System Architecture

```text
Offline / Periodic Ingestion (ingest.py & sync_website.py)
  ├── data/*.pdf ──► Qwen3-VL Layout Transcription ─────► data/extracted/*.md ──┐
  ├── ufe.edu.eg ──► Sitemap + HTML Table Scraper ─────► data/ufe_*.md ────────┼──► Semantic "## " Chunking
  └── Verified Campus Survey ──────────────────────────► data/campus_directory.md┘         │
                                                                                           ▼
                                                           knowledge_base.json (113 × 4096-D qwen3-embedding-8b)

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
  [3] Hybrid Domain & Campus Router + Vectorized Cosine Similarity + Threshold Gate (τ = 0.35)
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
├── rag_engine.py                 # Core retrieval, query rewriting, hybrid routing & generation engine
├── ingest.py                     # Multimodal PDF-to-Markdown extractor + incremental vector builder
├── sync_website.py               # Automated ufe.edu.eg sitemap & HTML table updater
├── eval.py                       # Fast 25-case CI regression test suite
├── knowledge_base.json           # Pre-computed 113-chunk vector index
├── requirements.txt              # Python package specifications
├── run.bat                       # One-click Windows launcher for the Streamlit chatbot
├── update.bat                    # One-click Windows updater to sync ufe.edu.eg & rebuild vectors
├── .github/workflows/            # Monthly automated GitHub Actions sync workflow
├── data/
│   ├── *.pdf                     # 6 official UFE engineering brochures
│   ├── extracted/*.md            # Inspectable VLM-transcribed Markdown per PDF
│   ├── campus_directory.md       # 55 verified El Shorouk campus rooms, labs & offices (EN/AR)
│   └── ufe_*.md                  # Structured ufe.edu.eg admissions, fees, programs & governance
└── research/
    ├── benchmark.py              # Reproducible 50-query × 4-model scientific benchmark & SVG plots
    ├── results/                  # Empirical metrics (CSV/JSON) and publication figures
    ├── UFE_Research_Proposal.pdf     # Deliverable: Formal Research Proposal (PDF)
    ├── UFE_IEEE_Paper.pdf            # Deliverable: IEEE Conference Paper (2-column IEEE format)
    └── UFE_Presentation_Slides.pdf   # Deliverable: 12-Slide Defense Presentation Deck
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
